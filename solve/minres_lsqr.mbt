// MINRES and LSQR Krylov subspace solvers.
//
// - `minres` (Paige & Saunders 1975): solves symmetric (possibly indefinite)
//   square linear systems `A x = b` using a three-term Lanczos recurrence and
//   Givens QR on the resulting tridiagonal matrix. Optional preconditioner must
//   be symmetric positive definite (`Identity`, `Jacobi` with positive diagonal,
//   `Ic0`, or `Ssor`).
// - `lsqr` (Paige & Saunders 1982): solves general rectangular least-squares
//   problems `min_x ||A x - b||_2^2 + damp^2 ||x||_2^2` via Golub-Kahan
//   bidiagonalization without explicitly forming `A^T A`.

///|
fn frobenius_norm(a : @csr.Csr[Double]) -> Double {
  norm2(a.vals())
}

///|
/// Minimum Residual (MINRES) solver for symmetric (possibly indefinite) linear
/// systems `A x = b`.
///
/// Rejects asymmetric matrices and non-SPD preconditioners (`Ilu0`, `Ilut`, or
/// preconditioners producing non-positive `r^T M^-1 r`).
pub fn minres(
  a : @csr.Csr[Double],
  b : Array[Double],
  options? : SolverOptions = SolverOptions::defaults(),
  precond? : Precond = Precond::Identity,
  initial? : Array[Double]? = None,
) -> SolveResult raise @err.SparseError {
  check_system(a, b)
  check_solver_options(options)
  match precond {
    Precond::Ilu0(_) | Precond::Ilut(_) =>
      raise @err.SparseError::UnsupportedMatrix(
        "minres: requires a symmetric positive definite preconditioner (identity, jacobi, or ic0)",
      )
    _ => ()
  }
  if !a.is_symmetric() {
    raise @err.SparseError::UnsupportedMatrix(
      "minres: matrix must be symmetric",
    )
  }
  let mag = system_magnitude(a, b)
  if mag < 1.0e-100 && mag > 0.0 {
    let s = SUBNORMAL_SCALE_FACTOR
    let scaled_a = a.scale(s)
    let scaled_b : Array[Double] = Array::make(b.length(), 0.0)
    for i = 0; i < b.length(); i = i + 1 {
      scaled_b[i] = b[i] * s
    }
    return minres(scaled_a, scaled_b, options~, precond~, initial~)
  }
  // Large-magnitude systems overflow in beta/dot products; normalize down.
  // Only identity preconditioning is scale-free without rebuilding the
  // preconditioner for the scaled matrix.
  if mag > 1.0e100 && precond is Precond::Identity {
    let s = 1.0 / mag
    let mut min_nz = 0.0
    for v in a.vals() {
      let av = Double::abs(v)
      if av > 0.0 && (min_nz == 0.0 || av < min_nz) {
        min_nz = av
      }
    }
    // Do not scale down when a nonzero matrix entry would underflow; that
    // would silently turn a singular/overflowing system into a trivial one.
    if min_nz == 0.0 || min_nz * s >= 1.0e-300 {
      let scaled_a = a.scale(s)
      let scaled_b : Array[Double] = Array::make(b.length(), 0.0)
      for i = 0; i < b.length(); i = i + 1 {
        scaled_b[i] = b[i] * s
      }
      return minres(scaled_a, scaled_b, options~, precond~, initial~)
    }
  }
  let n = a.nrows()
  let x = match initial {
    None => Array::make(n, 0.0)
    Some(x0) => {
      if x0.length() != n {
        raise @err.SparseError::DimensionMismatch(
          "minres: initial guess has length " +
          x0.length().to_string() +
          ", expected " +
          n.to_string(),
        )
      }
      if !is_finite_vector(x0) {
        raise @err.SparseError::UnsupportedMatrix(
          "minres: initial guess contains non-finite value",
        )
      }
      x0.copy()
    }
  }
  if n == 0 {
    return { x: [], iterations: 0, residual: 0.0, converged: true, }
  }
  let nb = norm2(b)
  if !is_finite_val(nb) {
    raise @err.SparseError::UnsupportedMatrix(
      "minres: right-hand side norm overflows floating-point range",
    )
  }
  if nb == 0.0 {
    return {
      x: Array::make(n, 0.0),
      iterations: 0,
      residual: 0.0,
      converged: true,
    }
  }
  let mut r1 = sub_vec(b, a.spmv(x))
  let init_res = norm2(r1) / nb
  if init_res <= options.tol {
    let true_res = relative_residual(a, x, b)
    if is_finite_val(true_res) && true_res <= options.tol {
      return { x, iterations: 0, residual: true_res, converged: true, }
    }
  }
  let mut y = precond.apply(r1)
  let beta1_sq = dot(r1, y)
  if !is_finite_val(beta1_sq) || beta1_sq < 0.0 {
    raise @err.SparseError::UnsupportedMatrix(
      "minres: preconditioner is not positive definite (r^T M^-1 r < 0 or non-finite)",
    )
  }
  let beta1 = Double::sqrt(beta1_sq)
  if beta1 == 0.0 {
    raise @err.SparseError::UnsupportedMatrix(
      "minres: initial preconditioned residual vanished",
    )
  }
  let mut r2 = r1.copy()
  let mut oldb = 0.0
  let mut beta = beta1
  let mut dbar = 0.0
  let mut epsln = 0.0
  let mut phibar = beta1
  let mut cs = -1.0
  let mut sn = 0.0
  let mut w : Array[Double] = Array::make(n, 0.0)
  let mut w2 : Array[Double] = Array::make(n, 0.0)
  let v : Array[Double] = Array::make(n, 0.0)
  let mut best_x = x.copy()
  let mut best_res = init_res
  let mut iters = 0
  for iter = 1; iter <= options.max_iter; iter = iter + 1 {
    iters = iter
    let s = 1.0 / beta
    for i = 0; i < n; i = i + 1 {
      v[i] = s * y[i]
    }
    let av = a.spmv(v)
    let y_next = av.copy()
    if iter >= 2 {
      let c_old = -beta / oldb
      axpy(c_old, r1, y_next)
    }
    let alfa = dot(v, y_next)
    if !is_finite_val(alfa) {
      raise @err.SparseError::UnsupportedMatrix(
        "minres: numerical breakdown (non-finite alpha) at iteration " +
        iter.to_string(),
      )
    }
    axpy(-alfa / beta, r2, y_next)
    r1 = r2
    r2 = y_next
    y = precond.apply(r2)
    oldb = beta
    let beta_sq = dot(r2, y)
    if !is_finite_val(beta_sq) {
      raise @err.SparseError::UnsupportedMatrix(
        "minres: numerical breakdown (non-finite beta^2) at iteration " +
        iter.to_string(),
      )
    }
    if beta_sq < -1.0e-12 * beta1_sq {
      raise @err.SparseError::UnsupportedMatrix(
        "minres: preconditioner is not positive definite at iteration " +
        iter.to_string(),
      )
    }
    beta = if beta_sq > 0.0 { Double::sqrt(beta_sq) } else { 0.0 }
    // Apply previous Givens rotation.
    let oldeps = epsln
    let delta = cs * dbar + sn * alfa
    let gbar = sn * dbar - cs * alfa
    epsln = sn * beta
    dbar = -cs * beta
    // Compute next Givens rotation.
    let gamma = hypot(gbar, beta)
    if gamma == 0.0 {
      break
    }
    cs = gbar / gamma
    sn = beta / gamma
    let phi = cs * phibar
    phibar = sn * phibar
    // Update search direction and solution iterate.
    let w1 = w2
    w2 = w
    let w_new : Array[Double] = Array::make(n, 0.0)
    for i = 0; i < n; i = i + 1 {
      w_new[i] = (v[i] - oldeps * w1[i] - delta * w2[i]) / gamma
    }
    w = w_new
    axpy(phi, w, x)
    let est_rel = phibar / beta1
    if est_rel <= options.tol || beta == 0.0 {
      if is_finite_vector(x) {
        let true_res = relative_residual(a, x, b)
        if is_finite_val(true_res) {
          if true_res < best_res {
            best_res = true_res
            best_x = x.copy()
          }
          if true_res <= options.tol {
            return { x, iterations: iter, residual: true_res, converged: true, }
          }
        }
      }
      if beta == 0.0 {
        break
      }
    }
  }
  let final_res = if is_finite_vector(x) {
    relative_residual(a, x, b)
  } else {
    best_res
  }
  if is_finite_val(final_res) && final_res < best_res {
    best_res = final_res
    best_x = x
  }
  if !is_finite_vector(best_x) || !is_finite_val(best_res) {
    raise @err.SparseError::UnsupportedMatrix(
      "minres: numerical breakdown produced non-finite iterate or residual",
    )
  }
  {
    x: best_x,
    iterations: iters,
    residual: best_res,
    converged: best_res <= options.tol,
  }
}

///|
/// LSQR solver (Paige & Saunders 1982) for general rectangular sparse
/// least-squares systems:
///
///   min_x  ||A x - b||_2^2 + damp^2 ||x||_2^2
///
/// Accepts overdetermined (`m > n`), square (`m == n`), and underdetermined
/// (`m < n`) matrices.
///
/// Convergence and reported `residual`:
/// - When `damp == 0.0` and the consistent relative residual
///   `||b - A x||_2 / ||b||_2 <= options.tol`, reports that value.
/// - Otherwise (inconsistent or damped least squares), reports the
///   normal-equation relative residual:
///   `||A^T (b - A x) - damp^2 x||_2 / (||A||_F * ||b - A x||_2 + damp^2 * ||x||_2)`.
pub fn lsqr(
  a : @csr.Csr[Double],
  b : Array[Double],
  options? : SolverOptions = SolverOptions::defaults(),
  damp? : Double = 0.0,
  initial? : Array[Double]? = None,
) -> SolveResult raise @err.SparseError {
  let m = a.nrows()
  let n = a.ncols()
  @err.check_sparse_shape(m, n)
  if b.length() != m {
    raise @err.SparseError::DimensionMismatch(
      "lsqr: b has length " +
      b.length().to_string() +
      ", expected " +
      m.to_string(),
    )
  }
  check_solver_options(options)
  if !(damp >= 0.0) || !is_finite_val(damp) {
    raise @err.SparseError::DimensionMismatch(
      "lsqr: damp must be non-negative and finite, got " + damp.to_string(),
    )
  }
  if !is_finite_vector(a.vals()) || !is_finite_vector(b) {
    raise @err.SparseError::UnsupportedMatrix(
      "lsqr: matrix or right-hand side contains non-finite value",
    )
  }
  let x = match initial {
    None => Array::make(n, 0.0)
    Some(x0) => {
      if x0.length() != n {
        raise @err.SparseError::DimensionMismatch(
          "lsqr: initial guess has length " +
          x0.length().to_string() +
          ", expected " +
          n.to_string(),
        )
      }
      if !is_finite_vector(x0) {
        raise @err.SparseError::UnsupportedMatrix(
          "lsqr: initial guess contains non-finite value",
        )
      }
      x0.copy()
    }
  }
  if n == 0 {
    let nb = norm2(b)
    return { x: [], iterations: 0, residual: nb, converged: nb == 0.0, }
  }
  if m == 0 {
    return { x, iterations: 0, residual: 0.0, converged: true, }
  }
  // Scale-invariant normalization for subnormal / extreme-magnitude systems.
  // Multiplying A, b (and damp) by a scalar does not change the minimizer or
  // any relative residual metric, but keeps all products in range.
  let mag0 = system_magnitude(a, b)
  let mag = if damp > mag0 { damp } else { mag0 }
  if mag > 0.0 && (mag < 1.0e-100 || mag > 1.0e100) {
    let mut s = 1.0
    if mag < 1.0e-100 {
      let mut cur = mag
      while cur < 1.0e-100 && cur > 0.0 {
        let f = SUBNORMAL_SCALE_FACTOR
        s = s * f
        cur = cur * f
      }
    } else {
      s = 1.0 / mag
      let mut min_nz = 0.0
      for v in a.vals() {
        let av = Double::abs(v)
        if av > 0.0 && (min_nz == 0.0 || av < min_nz) {
          min_nz = av
        }
      }
      if min_nz != 0.0 && min_nz * s < 1.0e-300 {
        s = 1.0
      }
    }
    if is_finite_val(s) && s != 1.0 {
      let scaled_a = a.scale(s)
      let scaled_b : Array[Double] = Array::make(b.length(), 0.0)
      for i = 0; i < b.length(); i = i + 1 {
        scaled_b[i] = b[i] * s
      }
      return lsqr(scaled_a, scaled_b, options~, damp=damp * s, initial~)
    }
  }
  let nb = norm2(b)
  let anorm = frobenius_norm(a)
  if !is_finite_val(nb) || !is_finite_val(anorm) {
    raise @err.SparseError::UnsupportedMatrix(
      "lsqr: matrix or right-hand side norm overflows floating-point range",
    )
  }
  if nb == 0.0 {
    return {
      x: Array::make(n, 0.0),
      iterations: 0,
      residual: 0.0,
      converged: true,
    }
  }
  let at = @csc.Csc::from_csr(a)
  let dampsq = damp * damp
  // Helper: evaluate true residuals (consistent_rel, normal_rel).
  let eval_metrics = fn(
    x_cur : Array[Double],
  ) -> (Double, Double) raise @err.SparseError {
    let r_cur = sub_vec(b, a.spmv(x_cur))
    let rn = norm2(r_cur)
    let xn = norm2(x_cur)
    let consistent_rel = rn / nb
    let atr = at.spmv_transpose(r_cur)
    if dampsq > 0.0 {
      axpy(-dampsq, x_cur, atr)
    }
    let atrn = norm2(atr)
    let denom = anorm * rn + dampsq * xn
    let normal_rel = if denom == 0.0 { atrn } else { atrn / denom }
    (consistent_rel, normal_rel)
  }
  let (init_cons, init_norm) = eval_metrics(x)
  if damp == 0.0 && init_cons <= options.tol {
    return { x, iterations: 0, residual: init_cons, converged: true, }
  }
  if init_norm <= options.tol {
    return { x, iterations: 0, residual: init_norm, converged: true, }
  }
  // Golub-Kahan bidiagonalization initialization.
  let u = sub_vec(b, a.spmv(x))
  let mut beta = norm2(u)
  if beta == 0.0 {
    return { x, iterations: 0, residual: 0.0, converged: true, }
  }
  for i = 0; i < m; i = i + 1 {
    u[i] = u[i] / beta
  }
  let v = at.spmv_transpose(u)
  let mut alfa = norm2(v)
  if alfa == 0.0 {
    let res = if damp == 0.0 && init_cons <= init_norm {
      init_cons
    } else {
      init_norm
    }
    return { x, iterations: 0, residual: res, converged: res <= options.tol, }
  }
  for i = 0; i < n; i = i + 1 {
    v[i] = v[i] / alfa
  }
  let w = v.copy()
  let mut phibar = beta
  let mut rhobar = alfa
  let mut iters = 0
  for iter = 1; iter <= options.max_iter; iter = iter + 1 {
    iters = iter
    // u = A v - alfa * u
    let av = a.spmv(v)
    for i = 0; i < m; i = i + 1 {
      u[i] = av[i] - alfa * u[i]
    }
    beta = norm2(u)
    if beta > 0.0 {
      for i = 0; i < m; i = i + 1 {
        u[i] = u[i] / beta
      }
    }
    // v = A^T u - beta * v
    let atu = at.spmv_transpose(u)
    for i = 0; i < n; i = i + 1 {
      v[i] = atu[i] - beta * v[i]
    }
    alfa = norm2(v)
    if alfa > 0.0 {
      for i = 0; i < n; i = i + 1 {
        v[i] = v[i] / alfa
      }
    }
    // Plane rotation to eliminate damping term when damp > 0.
    let mut rhobar1 = rhobar
    if damp > 0.0 {
      rhobar1 = hypot(rhobar, damp)
      let cs1 = rhobar / rhobar1
      phibar = cs1 * phibar
    }
    // Plane rotation to eliminate beta.
    let rho = hypot(rhobar1, beta)
    if rho == 0.0 {
      break
    }
    let cs = rhobar1 / rho
    let sn = beta / rho
    let theta = sn * alfa
    rhobar = -cs * alfa
    let phi = cs * phibar
    phibar = sn * phibar
    let t1 = phi / rho
    let t2 = -theta / rho
    for i = 0; i < n; i = i + 1 {
      x[i] = x[i] + t1 * w[i]
      w[i] = v[i] + t2 * w[i]
    }
    // Check estimated stopping criteria before verifying with true products.
    let est_cons = phibar / nb
    let est_norm = if anorm > 0.0 {
      Double::abs(alfa * cs) / anorm
    } else {
      0.0
    }
    if (damp == 0.0 && est_cons <= options.tol) ||
      est_norm <= options.tol ||
      alfa == 0.0 ||
      beta == 0.0 {
      if is_finite_vector(x) {
        let (true_cons, true_norm) = eval_metrics(x)
        if damp == 0.0 && is_finite_val(true_cons) && true_cons <= options.tol {
          return { x, iterations: iter, residual: true_cons, converged: true, }
        }
        if is_finite_val(true_norm) && true_norm <= options.tol {
          return { x, iterations: iter, residual: true_norm, converged: true, }
        }
      }
      if alfa == 0.0 {
        break
      }
    }
  }
  if !is_finite_vector(x) {
    raise @err.SparseError::UnsupportedMatrix(
      "lsqr: iterate overflowed floating-point range",
    )
  }
  let (final_cons, final_norm) = eval_metrics(x)
  if damp == 0.0 && is_finite_val(final_cons) && final_cons <= options.tol {
    return { x, iterations: iters, residual: final_cons, converged: true, }
  }
  {
    x,
    iterations: iters,
    residual: final_norm,
    converged: is_finite_val(final_norm) && final_norm <= options.tol,
  }
}
