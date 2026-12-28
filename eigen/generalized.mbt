// Generalized symmetric sparse eigenvalue solvers for `A x = lambda M x`,
// where `A` is symmetric and `M` is symmetric positive definite.
//
// - `lanczos_generalized`: Cholesky reduction `M = L L^T`, running standard
//   Lanczos on `S = L^{-1} A L^{-T}` and mapping eigenvectors back via
//   `x = L^{-T} y`.
// - `lanczos_generalized_shift_invert`: M-orthogonal Lanczos on
//   `(A - sigma M)^{-1} M` backed by AMD-ordered sparse LU, recovering interior
//   modes closest to `sigma`.

///|
/// Compute the generalized eigenpair residual norm `||A v - lambda M v||_2`.
fn gen_eigenpair_residual(
  a : @csr.Csr[Double],
  m : @csr.Csr[Double],
  lambda : Double,
  v : Array[Double],
) -> Double raise @err.SparseError {
  let av = a.spmv(v)
  let mv = m.spmv(v)
  for i = 0; i < v.length(); i = i + 1 {
    av[i] = av[i] - lambda * mv[i]
  }
  @solve.norm2(av)
}

///|
/// Build `A - sigma * M` in CSR format with sorted column indices per row.
fn linear_comb_csr(
  a : @csr.Csr[Double],
  m : @csr.Csr[Double],
  sigma : Double,
) -> @csr.Csr[Double] {
  let n = a.nrows()
  let arp = a.row_ptr()
  let aci = a.col_idx()
  let ava = a.vals()
  let mrp = m.row_ptr()
  let mci = m.col_idx()
  let mva = m.vals()
  let rp : Array[Int32] = Array::make(n + 1, 0)
  let ci : Array[Int32] = Array(capacity=ava.length() + mva.length())
  let va : Array[Double] = Array(capacity=ava.length() + mva.length())
  for i = 0; i < n; i = i + 1 {
    let mut pa = arp[i]
    let end_a = arp[i + 1]
    let mut pm = mrp[i]
    let end_m = mrp[i + 1]
    while pa < end_a && pm < end_m {
      let ca = aci[pa]
      let cm = mci[pm]
      if ca < cm {
        ci.push(ca)
        va.push(ava[pa])
        pa = pa + 1
      } else if cm < ca {
        let v = -sigma * mva[pm]
        if v != 0.0 {
          ci.push(cm)
          va.push(v)
        }
        pm = pm + 1
      } else {
        let v = ava[pa] - sigma * mva[pm]
        if v != 0.0 {
          ci.push(ca)
          va.push(v)
        }
        pa = pa + 1
        pm = pm + 1
      }
    }
    while pa < end_a {
      ci.push(aci[pa])
      va.push(ava[pa])
      pa = pa + 1
    }
    while pm < end_m {
      let v = -sigma * mva[pm]
      if v != 0.0 {
        ci.push(mci[pm])
        va.push(v)
      }
      pm = pm + 1
    }
    rp[i + 1] = ci.length()
  }
  @csr.Csr::new_unchecked(n, n, rp, ci, va)
}

///|
/// Validate inputs shared by generalized symmetric eigenvalue solvers.
fn check_gen_args(
  a : @csr.Csr[Double],
  m : @csr.Csr[Double],
  k : Int32,
  max_iter : Int32,
  tol : Double,
  ctx : String,
) -> Unit raise @err.SparseError {
  if a.nrows() != a.ncols() {
    raise @err.SparseError::NotSquare(a.nrows(), a.ncols())
  }
  @err.check_sparse_shape(a.nrows(), a.ncols())
  if m.nrows() != m.ncols() {
    raise @err.SparseError::NotSquare(m.nrows(), m.ncols())
  }
  @err.check_sparse_shape(m.nrows(), m.ncols())
  if a.nrows() != m.nrows() {
    raise @err.SparseError::DimensionMismatch(
      ctx + ": A and M dimensions do not match",
    )
  }
  let n = a.nrows()
  if k <= 0 || k > n {
    raise @err.SparseError::DimensionMismatch(
      ctx + ": k must be in 1.." + n.to_string() + ", got " + k.to_string(),
    )
  }
  if max_iter < k {
    raise @err.SparseError::DimensionMismatch(ctx + ": max_iter must be >= k")
  }
  if !(tol > 0.0) || !@solve.is_finite_val(tol) {
    raise @err.SparseError::DimensionMismatch(
      ctx + ": tol must be positive and finite",
    )
  }
  if !@solve.is_finite_vector(a.vals()) || !@solve.is_finite_vector(m.vals()) {
    raise @err.SparseError::UnsupportedMatrix(
      ctx + ": matrix contains non-finite value",
    )
  }
  if !a.is_symmetric() {
    raise @err.SparseError::UnsupportedMatrix(ctx + ": A must be symmetric")
  }
  if !m.is_symmetric() {
    raise @err.SparseError::UnsupportedMatrix(ctx + ": M must be symmetric")
  }
}

///|
/// Solve the generalized symmetric eigenproblem `A x = lambda M x` (`A`
/// symmetric, `M` symmetric positive definite) by reducing to standard form
/// `L^{-1} A L^{-T} y = lambda y` via sparse Cholesky `M = L L^T`.
///
/// Returned eigenvectors are M-normalized (`v_i^T M v_i = 1`).
pub fn lanczos_generalized(
  a : @csr.Csr[Double],
  m : @csr.Csr[Double],
  k : Int32,
  which~ : WhichEigen = WhichEigen::SmallestAlgebraic,
  max_iter~ : Int32 = 300,
  tol~ : Double = 1.0e-10,
  seed~ : Int32 = 42,
) -> EigenResult raise @err.SparseError {
  check_gen_args(a, m, k, max_iter, tol, "lanczos_generalized")
  let ma = eigen_max_abs_vals(a.vals())
  let mm = eigen_max_abs_vals(m.vals())
  let sf = eigen_auto_scale(if ma > mm { ma } else { mm })
  if sf != 1.0 {
    let r = lanczos_generalized(
      a.scale(sf),
      m.scale(sf),
      k,
      which~,
      max_iter~,
      tol~,
      seed~,
    )
    let sq = Double::sqrt(sf)
    let vecs : Array[Array[Double]] = Array::makei(r.vectors.length(), i => {
      r.vectors[i].map(x => x * sq)
    })
    let res : Array[Double] = Array::makei(r.residuals.length(), i => {
      r.residuals[i] / sq
    })
    return {
      values: r.values,
      vectors: vecs,
      residuals: res,
      converged: r.converged,
      iterations: r.iterations,
    }
  }
  let n = a.nrows()
  let chol = @solve.CholeskyFactor::new(m)
  let (vals, y_vecs, iters) = lanczos_core(
    n,
    y => chol.solve_lower(a.spmv(chol.solve_upper(y))),
    k,
    which,
    max_iter,
    tol,
    seed,
  )
  let vecs : Array[Array[Double]] = Array(capacity=k)
  let residuals : Array[Double] = Array(capacity=k)
  let mut converged = 0
  for i = 0; i < k; i = i + 1 {
    let v = chol.solve_upper(y_vecs[i])
    let mv = m.spmv(v)
    let mnorm_sq = @solve.dot(v, mv)
    if mnorm_sq > 0.0 && @solve.is_finite_val(mnorm_sq) {
      let inv_mn = 1.0 / Double::sqrt(mnorm_sq)
      for j = 0; j < n; j = j + 1 {
        v[j] = v[j] * inv_mn
      }
    }
    let res = gen_eigenpair_residual(a, m, vals[i], v)
    vecs.push(v)
    residuals.push(res)
    let scale = if Double::abs(vals[i]) > 1.0 {
      Double::abs(vals[i])
    } else {
      1.0
    }
    if res <= tol * scale {
      converged = converged + 1
    }
  }
  { values: vals, vectors: vecs, residuals, converged, iterations: iters, }
}

///|
/// Two-pass M-orthogonal Classical Gram-Schmidt against `basis[0..count)`
/// where `m_basis[j] = M * basis[j]`.
fn reorthogonalize_m(
  w : Array[Double],
  basis : Array[Array[Double]],
  m_basis : Array[Array[Double]],
  count : Int32,
) -> Unit raise @err.SparseError {
  let n = w.length()
  for _pass = 0; _pass < 2; _pass = _pass + 1 {
    for j = 0; j < count; j = j + 1 {
      let mqj = m_basis[j]
      let qj = basis[j]
      let proj = @solve.dot(mqj, w)
      for i = 0; i < n; i = i + 1 {
        w[i] = w[i] - proj * qj[i]
      }
    }
  }
}

///|
/// Compute the `k` generalized eigenpairs of `A x = lambda M x` closest to
/// shift `sigma` using M-orthogonal shift-and-invert Lanczos backed by
/// AMD-ordered sparse LU on `A - sigma M`.
pub fn lanczos_generalized_shift_invert(
  a : @csr.Csr[Double],
  m : @csr.Csr[Double],
  sigma : Double,
  k : Int32,
  max_iter~ : Int32 = 300,
  tol~ : Double = 1.0e-10,
  seed~ : Int32 = 42,
) -> EigenResult raise @err.SparseError {
  check_gen_args(a, m, k, max_iter, tol, "lanczos_generalized_shift_invert")
  if !@solve.is_finite_val(sigma) {
    raise @err.SparseError::DimensionMismatch(
      "lanczos_generalized_shift_invert: sigma must be finite",
    )
  }
  let n = a.nrows()
  // Normalize the operator (A - sigma M)^{-1} M by scaling the factorized
  // shifted matrix so its inverse eigenvalues stay O(1). Scaling only the
  // shifted matrix changes mu -> mu / d; the mapping lambda = sigma + 1/mu
  // is compensated with lambda_scale = 1/d.
  let ma = eigen_max_abs_vals(a.vals())
  let mm = eigen_max_abs_vals(m.vals())
  let sig_scale = Double::abs(sigma) * mm
  let shift_mag = if ma > sig_scale { ma } else { sig_scale }
  let d = if shift_mag > 0.0 && mm > 0.0 { mm / shift_mag } else { 1.0 }
  let use_scale = d > 0.0 && @solve.is_finite_val(d) && d != 1.0
  let lambda_scale = if use_scale { 1.0 / d } else { 1.0 }
  let shifted_raw = linear_comb_csr(a, m, sigma)
  let shifted = if use_scale { shifted_raw.scale(d) } else { shifted_raw }
  let lu = @solve.LuFactor::new_with_amd(shifted)
  let rng = SeedRng::new(seed)
  let m_cap = if max_iter < n { max_iter } else { n }
  @err.check_workspace_capacity(
    2L * m_cap.to_int64() * n.to_int64() + m_cap.to_int64() * m_cap.to_int64(),
  )
  let basis : Array[Array[Double]] = Array(capacity=m_cap)
  let m_basis : Array[Array[Double]] = Array(capacity=m_cap)
  let alphas : Array[Double] = Array(capacity=m_cap)
  let betas : Array[Double] = Array(capacity=m_cap)
  // Helper: sample a fresh M-unit vector orthogonal to existing basis.
  let make_m_unit = fn(
    count : Int32,
  ) -> (Array[Double], Array[Double]) raise @err.SparseError {
    for _attempt = 0; _attempt < 8; _attempt = _attempt + 1 {
      let v : Array[Double] = Array::makei(n, _ => rng.uniform_sym())
      reorthogonalize_m(v, basis, m_basis, count)
      let mv = m.spmv(v)
      let norm_sq = @solve.dot(v, mv)
      if norm_sq < -1.0e-12 * @solve.norm2(v) * @solve.norm2(mv) {
        raise @err.SparseError::UnsupportedMatrix(
          "lanczos_generalized_shift_invert: M is not positive definite",
        )
      }
      if norm_sq > 1.0e-24 && @solve.is_finite_val(norm_sq) {
        let inv = 1.0 / Double::sqrt(norm_sq)
        for i = 0; i < n; i = i + 1 {
          v[i] = v[i] * inv
          mv[i] = mv[i] * inv
        }
        return (v, mv)
      }
    }
    // Canonical basis fallback.
    let mut best_v : Array[Double] = Array::make(n, 0.0)
    let mut best_mv : Array[Double] = Array::make(n, 0.0)
    let mut best_sq = 0.0
    for idx = 0; idx < n; idx = idx + 1 {
      let v : Array[Double] = Array::make(n, 0.0)
      v[idx] = 1.0
      reorthogonalize_m(v, basis, m_basis, count)
      let mv = m.spmv(v)
      let sq = @solve.dot(v, mv)
      if sq > best_sq {
        best_sq = sq
        best_v = v
        best_mv = mv
      }
    }
    if best_sq > 0.0 {
      let inv = 1.0 / Double::sqrt(best_sq)
      for i = 0; i < n; i = i + 1 {
        best_v[i] = best_v[i] * inv
        best_mv[i] = best_mv[i] * inv
      }
    }
    (best_v, best_mv)
  }
  let (q0, mq0) = make_m_unit(0)
  basis.push(q0)
  m_basis.push(mq0)
  let mut steps = 0
  let mut beta_prev = 0.0
  let mut max_alpha_seen = 0.0
  let min_check = if n < k + 4 { n } else { k + 4 }
  let mut mu_vals : Array[Double] = []
  let mut vecs : Array[Array[Double]] = []
  for j = 0; j < m_cap; j = j + 1 {
    let qj = basis[j]
    let mqj = m_basis[j]
    let w = lu.solve(mqj)
    if j > 0 {
      let q_prev = basis[j - 1]
      for i = 0; i < n; i = i + 1 {
        w[i] = w[i] - beta_prev * q_prev[i]
      }
    }
    let alpha = @solve.dot(mqj, w)
    if !@solve.is_finite_val(alpha) {
      raise @err.SparseError::UnsupportedMatrix(
        "lanczos_generalized_shift_invert: non-finite Rayleigh quotient",
      )
    }
    for i = 0; i < n; i = i + 1 {
      w[i] = w[i] - alpha * qj[i]
    }
    reorthogonalize_m(w, basis, m_basis, j + 1)
    let mw = m.spmv(w)
    let beta_sq = @solve.dot(w, mw)
    if !@solve.is_finite_val(beta_sq) {
      raise @err.SparseError::UnsupportedMatrix(
        "lanczos_generalized_shift_invert: non-finite M-norm",
      )
    }
    let beta = if beta_sq > 0.0 { Double::sqrt(beta_sq) } else { 0.0 }
    alphas.push(alpha)
    if Double::abs(alpha) > max_alpha_seen {
      max_alpha_seen = Double::abs(alpha)
    }
    steps = j + 1
    let should_check = steps == m_cap ||
      (steps >= min_check && (steps == k || (steps - min_check) % 5 == 0))
    if should_check {
      let (evals, z) = tridiag_sym_eigen(alphas, betas)
      let ord = select_order(evals, WhichEigen::LargestMagnitude)
      let mut all_conv = true
      for r = 0; r < k; r = r + 1 {
        let idx = ord[r]
        let bound = beta * Double::abs(z[(steps - 1) * steps + idx])
        let scale = if Double::abs(evals[idx]) > 1.0 {
          Double::abs(evals[idx])
        } else {
          1.0
        }
        if bound > tol * scale {
          all_conv = false
          break
        }
      }
      if all_conv || steps == m_cap {
        mu_vals = Array(capacity=k)
        vecs = Array(capacity=k)
        for r = 0; r < k; r = r + 1 {
          let idx = ord[r]
          mu_vals.push(evals[idx])
          let v : Array[Double] = Array::make(n, 0.0)
          for p = 0; p < steps; p = p + 1 {
            let coef = z[p * steps + idx]
            let qp = basis[p]
            for i = 0; i < n; i = i + 1 {
              v[i] = v[i] + coef * qp[i]
            }
          }
          let mv = m.spmv(v)
          let mn_sq = @solve.dot(v, mv)
          if mn_sq > 0.0 {
            let inv = 1.0 / Double::sqrt(mn_sq)
            for i = 0; i < n; i = i + 1 {
              v[i] = v[i] * inv
            }
          }
          vecs.push(v)
        }
        break
      }
    }
    if steps < m_cap {
      let scale = if max_alpha_seen > 0.0 { max_alpha_seen } else { 1.0 }
      if beta <= 1.0e-13 * scale {
        betas.push(0.0)
        beta_prev = 0.0
        let (qn, mqn) = make_m_unit(steps)
        basis.push(qn)
        m_basis.push(mqn)
      } else {
        betas.push(beta)
        beta_prev = beta
        let qn : Array[Double] = Array::makei(n, i => w[i] / beta)
        let mqn : Array[Double] = Array::makei(n, i => mw[i] / beta)
        basis.push(qn)
        m_basis.push(mqn)
      }
    }
  }
  let pairs : Array[(Double, Array[Double], Double)] = Array(capacity=k)
  for i = 0; i < k; i = i + 1 {
    let mu = mu_vals[i]
    if mu == 0.0 || !@solve.is_finite_val(mu) {
      raise @err.SparseError::SingularPivot(i, mu)
    }
    let lambda = sigma + lambda_scale / mu
    let res = gen_eigenpair_residual(a, m, lambda, vecs[i])
    pairs.push((lambda, vecs[i], res))
  }
  pairs.sort_by((p, q) => {
    Double::abs(p.0 - sigma).compare(Double::abs(q.0 - sigma))
  })
  let values : Array[Double] = Array(capacity=k)
  let vectors : Array[Array[Double]] = Array(capacity=k)
  let residuals : Array[Double] = Array(capacity=k)
  let mut converged = 0
  for p in pairs {
    values.push(p.0)
    vectors.push(p.1)
    residuals.push(p.2)
    let scale = if Double::abs(p.0) > 1.0 { Double::abs(p.0) } else { 1.0 }
    if p.2 <= tol * scale {
      converged = converged + 1
    }
  }
  { values, vectors, residuals, converged, iterations: steps, }
}
