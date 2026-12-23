// Transpose-Free Quasi-Minimal Residual (TFQMR) solver.
//
// Follows Freund (1993) and Saad, "Iterative Methods for Sparse Linear
// Systems", 2nd edition, Algorithm 7.8: a BiCG-like recurrence for `u`, `v`,
// and `w` combined with two quasi-minimal residual half-steps per outer cycle.
// Only products with `A` and the preconditioner are needed; no product with
// `A^T` is formed.

///|
/// Transpose-Free Quasi-Minimal Residual (TFQMR) solver for general square
/// sparse systems `A x = b`.
///
/// Supports every `Precond` variant, warm starts through `initial`, and
/// extreme-scale normalization (subnormal systems are scaled up with
/// `SUBNORMAL_SCALE_FACTOR`; very large systems are scaled down when no
/// nonzero entry would underflow). Candidate iterates are checked with the
/// compensated true relative residual `relative_residual` before convergence
/// is reported.
///
/// Raises `DimensionMismatch` for incompatible shapes or invalid options and
/// `UnsupportedMatrix` for non-finite input or numerical breakdown (zero
/// BiCG scalar or non-finite recurrence coefficient).
pub fn tfqmr(
  a : @csr.Csr[Double],
  b : Array[Double],
  options? : SolverOptions = SolverOptions::defaults(),
  precond? : Precond = Precond::Identity,
  initial? : Array[Double]? = None,
) -> SolveResult raise @err.SparseError {
  check_system(a, b)
  check_solver_options(options)
  let mag = system_magnitude(a, b)
  if mag > 0.0 && mag < 1.0e-100 {
    let s = SUBNORMAL_SCALE_FACTOR
    let scaled_a = a.scale(s)
    let scaled_b : Array[Double] = Array::make(b.length(), 0.0)
    for i = 0; i < b.length(); i = i + 1 {
      scaled_b[i] = b[i] * s
    }
    return tfqmr(scaled_a, scaled_b, options~, precond~, initial~)
  }
  if mag > 1.0e100 && is_finite_val(mag) {
    let s = 1.0 / mag
    let mut min_nz = 0.0
    for v in a.vals() {
      let av = Double::abs(v)
      if av > 0.0 && (min_nz == 0.0 || av < min_nz) {
        min_nz = av
      }
    }
    for v in b {
      let av = Double::abs(v)
      if av > 0.0 && (min_nz == 0.0 || av < min_nz) {
        min_nz = av
      }
    }
    // Refuse to scale down when a nonzero entry would underflow: that could
    // silently turn a nonsingular system into a trivial or singular one.
    if min_nz == 0.0 || min_nz * s >= 1.0e-300 {
      let scaled_a = a.scale(s)
      let scaled_b : Array[Double] = Array::make(b.length(), 0.0)
      for i = 0; i < b.length(); i = i + 1 {
        scaled_b[i] = b[i] * s
      }
      return tfqmr(scaled_a, scaled_b, options~, precond~, initial~)
    }
  }
  let n = a.nrows()
  // If the right-hand side itself is far outside the normal square-safe
  // range, solve an exactly power-of-two scaled system and rescale x back.
  let mut bmax = 0.0
  for v in b {
    let av = Double::abs(v)
    if av > bmax {
      bmax = av
    }
  }
  if bmax > 0.0 {
    let eb = binary_exponent(bmax)
    if eb < -200 || eb > 200 {
      let b_s : Array[Double] = Array::makei(n, i => @math.scalbn(b[i], -eb))
      let init_s : Array[Double]? = match initial {
        None => None
        Some(x0) => {
          if x0.length() != n {
            raise @err.SparseError::DimensionMismatch(
              "initial guess has length " +
              x0.length().to_string() +
              ", expected " +
              n.to_string(),
            )
          }
          if !is_finite_vector(x0) {
            raise @err.SparseError::UnsupportedMatrix(
              "starting_point: initial guess contains non-finite values",
            )
          }
          Some(Array::makei(n, i => @math.scalbn(x0[i], -eb)))
        }
      }
      let res = tfqmr(a, b_s, options~, precond~, initial=init_s)
      let x : Array[Double] = Array::make(n, 0.0)
      for i = 0; i < n; i = i + 1 {
        x[i] = @math.scalbn(res.x[i], eb)
      }
      if !is_finite_vector(x) {
        raise @err.SparseError::UnsupportedMatrix(
          "tfqmr: rescaled solution overflowed floating-point range",
        )
      }
      let true_res = relative_residual(a, x, b)
      if !is_finite_val(true_res) {
        raise @err.SparseError::UnsupportedMatrix(
          "tfqmr: rescaled solution has non-finite relative residual",
        )
      }
      return {
        x,
        iterations: res.iterations,
        residual: true_res,
        converged: res.converged && true_res <= options.tol,
      }
    }
  }
  let x = starting_point(a, initial)
  let nb = norm2(b)
  if !is_finite_val(nb) {
    raise @err.SparseError::UnsupportedMatrix(
      "tfqmr: right-hand side norm is non-finite or overflows floating-point representation",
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
  let r0 = sub_vec(b, a.spmv(x))
  let init_est = norm2(r0) / nb
  if init_est <= options.tol {
    if is_finite_vector(x) {
      let true_res = relative_residual(a, x, b)
      if is_finite_val(true_res) && true_res <= options.tol {
        return { x, iterations: 0, residual: true_res, converged: true, }
      }
    }
  }
  let rstar = r0.copy()
  let w = r0.copy()
  let mut u = r0.copy()
  let r = r0.copy()
  let d : Array[Double] = Array::make(n, 0.0)
  let mut tau = norm2(r)
  if !is_finite_val(tau) {
    raise @err.SparseError::UnsupportedMatrix(
      "tfqmr: numerical breakdown: residual norm is non-finite",
    )
  }
  if tau == 0.0 {
    raise @err.SparseError::UnsupportedMatrix(
      "tfqmr: numerical breakdown: residual norm underflowed to zero",
    )
  }
  let mut theta = 0.0
  let mut eta = 0.0
  let mut rho_1 = dot(rstar, r)
  if !is_finite_val(rho_1) {
    raise @err.SparseError::UnsupportedMatrix(
      "tfqmr: numerical breakdown: initial rho is non-finite",
    )
  }
  if rho_1 == 0.0 {
    raise @err.SparseError::UnsupportedMatrix(
      "tfqmr: numerical breakdown: initial rho became zero",
    )
  }
  let mut u_hat = precond.apply(u)
  if !is_finite_vector(u_hat) {
    raise @err.SparseError::UnsupportedMatrix(
      "tfqmr: preconditioner produced non-finite vector",
    )
  }
  let mut au_hat = a.spmv(u_hat)
  let v = au_hat.copy()
  let mut alpha = 0.0
  let mut first_half = true
  let mut iterations = 0
  while iterations < options.max_iter {
    iterations = iterations + 1
    let mut u_cand : Array[Double] = []
    if first_half {
      let vr = dot(rstar, v)
      if !is_finite_val(vr) {
        raise @err.SparseError::UnsupportedMatrix(
          "tfqmr: numerical breakdown: (r0*, v) is non-finite at iteration " +
          iterations.to_string(),
        )
      }
      if vr == 0.0 {
        raise @err.SparseError::UnsupportedMatrix(
          "tfqmr: numerical breakdown: (r0*, v) became zero at iteration " +
          iterations.to_string(),
        )
      }
      alpha = rho_1 / vr
      if !is_finite_val(alpha) || alpha == 0.0 {
        raise @err.SparseError::UnsupportedMatrix(
          "tfqmr: numerical breakdown: alpha is non-finite or zero at iteration " +
          iterations.to_string(),
        )
      }
      u_cand = Array::make(n, 0.0)
      for i = 0; i < n; i = i + 1 {
        u_cand[i] = u[i] - alpha * v[i]
      }
    }
    // w <- w - alpha * A M^-1 u (cached u_hat / au_hat).
    axpy(-alpha, au_hat, w)
    if !is_finite_vector(w) {
      raise @err.SparseError::UnsupportedMatrix(
        "tfqmr: numerical breakdown: w is non-finite at iteration " +
        iterations.to_string(),
      )
    }
    // d <- u_hat + (theta^2 / alpha) * eta * d.
    let factor = theta * theta / alpha * eta
    if !is_finite_val(factor) {
      raise @err.SparseError::UnsupportedMatrix(
        "tfqmr: numerical breakdown: direction scaling is non-finite at iteration " +
        iterations.to_string(),
      )
    }
    for i = 0; i < n; i = i + 1 {
      d[i] = u_hat[i] + factor * d[i]
    }
    if !is_finite_vector(d) {
      raise @err.SparseError::UnsupportedMatrix(
        "tfqmr: numerical breakdown: direction is non-finite at iteration " +
        iterations.to_string(),
      )
    }
    // Quasi-minimal residual rotation.
    if tau == 0.0 || !is_finite_val(tau) {
      raise @err.SparseError::UnsupportedMatrix(
        "tfqmr: numerical breakdown: tau is non-finite or zero at iteration " +
        iterations.to_string(),
      )
    }
    theta = norm2(w) / tau
    if !is_finite_val(theta) {
      raise @err.SparseError::UnsupportedMatrix(
        "tfqmr: numerical breakdown: theta is non-finite at iteration " +
        iterations.to_string(),
      )
    }
    let hyp = hypot(theta, 1.0)
    let c = 1.0 / hyp
    tau = tau * (theta * c)
    eta = c * c * alpha
    if !is_finite_val(eta) {
      raise @err.SparseError::UnsupportedMatrix(
        "tfqmr: numerical breakdown: eta is non-finite at iteration " +
        iterations.to_string(),
      )
    }
    // x <- x + eta * d, r <- r - eta * A d.
    axpy(eta, d, x)
    if !is_finite_vector(x) {
      raise @err.SparseError::UnsupportedMatrix(
        "tfqmr: numerical breakdown: iterate is non-finite at iteration " +
        iterations.to_string(),
      )
    }
    let ad = a.spmv(d)
    axpy(-eta, ad, r)
    let est = norm2(r) / nb
    if !is_finite_val(est) {
      raise @err.SparseError::UnsupportedMatrix(
        "tfqmr: numerical breakdown: recursive residual is non-finite at iteration " +
        iterations.to_string(),
      )
    }
    if est <= options.tol {
      let true_res = relative_residual(a, x, b)
      if is_finite_val(true_res) && true_res <= options.tol {
        return { x, iterations, residual: true_res, converged: true, }
      }
    }
    if first_half {
      // Complete the first half of the cycle: u <- u - alpha v, and refresh
      // the preconditioned action of u for the second half-step.
      u = u_cand
      u_hat = precond.apply(u)
      if !is_finite_vector(u_hat) {
        raise @err.SparseError::UnsupportedMatrix(
          "tfqmr: preconditioner produced non-finite vector at iteration " +
          iterations.to_string(),
        )
      }
      au_hat = a.spmv(u_hat)
      first_half = false
    } else {
      // Complete the second half of the cycle: update rho, beta, u, and v.
      let rho_2 = rho_1
      let rho_new = dot(rstar, w)
      if !is_finite_val(rho_new) {
        raise @err.SparseError::UnsupportedMatrix(
          "tfqmr: numerical breakdown: rho is non-finite at iteration " +
          iterations.to_string(),
        )
      }
      if rho_new == 0.0 {
        raise @err.SparseError::UnsupportedMatrix(
          "tfqmr: numerical breakdown: rho became zero at iteration " +
          iterations.to_string(),
        )
      }
      if rho_2 == 0.0 {
        raise @err.SparseError::UnsupportedMatrix(
          "tfqmr: numerical breakdown: previous rho is zero at iteration " +
          iterations.to_string(),
        )
      }
      let beta = rho_new / rho_2
      if !is_finite_val(beta) {
        raise @err.SparseError::UnsupportedMatrix(
          "tfqmr: numerical breakdown: beta is non-finite at iteration " +
          iterations.to_string(),
        )
      }
      rho_1 = rho_new
      let u_new : Array[Double] = Array::make(n, 0.0)
      for i = 0; i < n; i = i + 1 {
        u_new[i] = w[i] + beta * u[i]
      }
      let new_hat = precond.apply(u_new)
      if !is_finite_vector(new_hat) {
        raise @err.SparseError::UnsupportedMatrix(
          "tfqmr: preconditioner produced non-finite vector at iteration " +
          iterations.to_string(),
        )
      }
      let new_au = a.spmv(new_hat)
      for i = 0; i < n; i = i + 1 {
        v[i] = new_au[i] + beta * (au_hat[i] + beta * v[i])
      }
      if !is_finite_vector(v) {
        raise @err.SparseError::UnsupportedMatrix(
          "tfqmr: numerical breakdown: v is non-finite at iteration " +
          iterations.to_string(),
        )
      }
      u = u_new
      u_hat = new_hat
      au_hat = new_au
      first_half = true
    }
  }
  let final_res = relative_residual(a, x, b)
  if !is_finite_vector(x) || !is_finite_val(final_res) {
    raise @err.SparseError::UnsupportedMatrix(
      "tfqmr: numerical breakdown: iterate or verified residual is non-finite",
    )
  }
  { x, iterations, residual: final_res, converged: false, }
}
