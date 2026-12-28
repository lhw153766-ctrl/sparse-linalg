// Symmetric sparse eigenvalue solvers: Lanczos with full reorthogonalization,
// shift-and-invert Lanczos (via AMD-ordered sparse LU), and power iteration.
//
// Uses EISPACK-style implicit Wilkinson-shift QR (`tql2`) to diagonalize the
// Lanczos tridiagonal matrix `T_m`. Full two-pass Classical Gram-Schmidt
// reorthogonalization prevents loss of orthogonality and spurious duplicate
// Ritz values without complicating the API with restart tuning.

///|
/// Selection criterion for which eigenvalues to return.
#derive(Debug, Eq)
pub(all) enum WhichEigen {
  /// Largest algebraic eigenvalues (rightmost on the real line).
  LargestAlgebraic
  /// Smallest algebraic eigenvalues (leftmost on the real line).
  SmallestAlgebraic
  /// Largest eigenvalues by absolute value.
  LargestMagnitude
}

///|
/// Result of a sparse symmetric eigenvalue computation.
#derive(Debug)
pub(all) struct EigenResult {
  /// Computed eigenvalues ordered according to the requested selection mode.
  values : Array[Double]
  /// Corresponding unit eigenvectors (`vectors[i]` matches `values[i]`).
  vectors : Array[Array[Double]]
  /// True residual norms `||A v_i - lambda_i v_i||_2` for each returned pair.
  residuals : Array[Double]
  /// Number of returned eigenpairs meeting the convergence tolerance.
  converged : Int32
  /// Number of Lanczos or power iterations performed.
  iterations : Int32
}

///|
/// Deterministic MINSTD Lehmer generator for starting vectors.
priv struct SeedRng {
  mut state : Int64
}

///|
fn SeedRng::new(seed : Int32) -> SeedRng {
  let raw = (seed.to_int64() & 0x7fffffffL) % 2147483647L
  { state: if raw == 0L { 1L } else { raw }, }
}

///|
fn SeedRng::uniform_sym(self : SeedRng) -> Double {
  self.state = self.state * 48271L % 2147483647L
  2.0 * (self.state.to_double() / 2147483647.0) - 1.0
}

///|
/// Diagonalize a symmetric tridiagonal matrix with diagonal `diag` and
/// sub/super-diagonal `off` using implicit Wilkinson-shift QR (`tql2`).
///
/// Returns `(eigenvalues, eigenvectors_row_major)` where column `j` of
/// `eigenvectors` (`z[row * m + j]`) is the unit eigenvector for `eigenvalues[j]`.
fn tridiag_sym_eigen(
  diag : Array[Double],
  off : Array[Double],
) -> (Array[Double], Array[Double]) raise @err.SparseError {
  let m = diag.length()
  if m == 0 {
    return ([], [])
  }
  let d = diag.copy()
  let e : Array[Double] = Array::make(m, 0.0)
  for i = 0; i < m - 1; i = i + 1 {
    e[i] = off[i]
  }
  e[m - 1] = 0.0
  // Row-major eigenvector matrix initialized to identity.
  let z : Array[Double] = Array::make(m * m, 0.0)
  for i = 0; i < m; i = i + 1 {
    z[i * m + i] = 1.0
  }
  let eps = 2.220446049250313e-16
  let max_qr_iter = 60 * m + 60
  for l = 0; l < m; l = l + 1 {
    let mut iter = 0
    while true {
      let mut mm = l
      while mm < m - 1 {
        let dd = Double::abs(d[mm]) + Double::abs(d[mm + 1])
        if Double::abs(e[mm]) <= eps * dd {
          break
        }
        mm = mm + 1
      }
      if mm == l {
        break
      }
      if iter >= max_qr_iter {
        raise @err.SparseError::NotConverged(iter, Double::abs(e[l]))
      }
      iter = iter + 1
      // Wilkinson shift from leading 2x2 submatrix.
      let mut g = (d[l + 1] - d[l]) / (2.0 * e[l])
      let r0 = @solve.hypot(g, 1.0)
      let signed_r = if g >= 0.0 { r0 } else { -r0 }
      g = d[mm] - d[l] + e[l] / (g + signed_r)
      let mut s = 1.0
      let mut c = 1.0
      let mut p = 0.0
      let mut deflated = false
      for i = mm - 1; i >= l; i = i - 1 {
        let f = s * e[i]
        let b = c * e[i]
        let r = @solve.hypot(f, g)
        e[i + 1] = r
        if r == 0.0 {
          d[i + 1] = d[i + 1] - p
          e[mm] = 0.0
          deflated = true
          break
        }
        s = f / r
        c = g / r
        g = d[i + 1] - p
        let r2 = (d[i] - g) * s + 2.0 * c * b
        p = s * r2
        d[i + 1] = g + p
        g = c * r2 - b
        for row = 0; row < m; row = row + 1 {
          let base = row * m
          let fz = z[base + i + 1]
          z[base + i + 1] = s * z[base + i] + c * fz
          z[base + i] = c * z[base + i] - s * fz
        }
      }
      if deflated {
        continue
      }
      d[l] = d[l] - p
      e[l] = g
      e[mm] = 0.0
    }
  }
  (d, z)
}

///|
/// Return indices sorting eigenvalues according to `which` (best first).
fn select_order(evals : Array[Double], which : WhichEigen) -> Array[Int32] {
  let idx : Array[Int32] = Array::makei(evals.length(), i => i)
  match which {
    LargestAlgebraic => idx.sort_by((i, j) => evals[j].compare(evals[i]))
    SmallestAlgebraic => idx.sort_by((i, j) => evals[i].compare(evals[j]))
    LargestMagnitude =>
      idx.sort_by((i, j) => Double::abs(evals[j]).compare(Double::abs(evals[i])))
  }
  idx
}

///|
/// Two-pass Classical Gram-Schmidt orthogonalization of `w` against `basis[0..count)`.
fn reorthogonalize(
  w : Array[Double],
  basis : Array[Array[Double]],
  count : Int32,
) -> Unit raise @err.SparseError {
  let n = w.length()
  for _pass = 0; _pass < 2; _pass = _pass + 1 {
    for j = 0; j < count; j = j + 1 {
      let qj = basis[j]
      let proj = @solve.dot(qj, w)
      for i = 0; i < n; i = i + 1 {
        w[i] = w[i] - proj * qj[i]
      }
    }
  }
}

///|
/// Build a normalized random vector orthogonal to `basis[0..count)`.
fn fresh_orthogonal_vector(
  rng : SeedRng,
  n : Int32,
  basis : Array[Array[Double]],
  count : Int32,
) -> Array[Double] raise @err.SparseError {
  for _attempt = 0; _attempt < 8; _attempt = _attempt + 1 {
    let v : Array[Double] = Array::makei(n, _ => rng.uniform_sym())
    reorthogonalize(v, basis, count)
    let nv = @solve.norm2(v)
    if nv > 1.0e-12 && @solve.is_finite_val(nv) {
      for i = 0; i < n; i = i + 1 {
        v[i] = v[i] / nv
      }
      return v
    }
  }
  // Fallback: pick canonical basis vector with largest remaining norm.
  let mut best_v : Array[Double] = Array::make(n, 0.0)
  let mut best_norm = 0.0
  for idx = 0; idx < n; idx = idx + 1 {
    let v : Array[Double] = Array::make(n, 0.0)
    v[idx] = 1.0
    reorthogonalize(v, basis, count)
    let nv = @solve.norm2(v)
    if nv > best_norm {
      best_norm = nv
      best_v = v
    }
  }
  if best_norm > 0.0 {
    for i = 0; i < n; i = i + 1 {
      best_v[i] = best_v[i] / best_norm
    }
  }
  best_v
}

///|
/// Compute the residual norm `||A v - lambda v||_2`.
fn eigenpair_residual(
  a : @csr.Csr[Double],
  lambda : Double,
  v : Array[Double],
) -> Double raise @err.SparseError {
  let av = a.spmv(v)
  for i = 0; i < v.length(); i = i + 1 {
    av[i] = av[i] - lambda * v[i]
  }
  @solve.norm2(av)
}

///|
/// Core symmetric Lanczos iteration over an arbitrary symmetric operator `op`.
fn lanczos_core(
  n : Int32,
  op : (Array[Double]) -> Array[Double] raise @err.SparseError,
  k : Int32,
  which : WhichEigen,
  max_iter : Int32,
  tol : Double,
  seed : Int32,
) -> (Array[Double], Array[Array[Double]], Int32) raise @err.SparseError {
  let rng = SeedRng::new(seed)
  let m_cap = if max_iter < n { max_iter } else { n }
  @err.check_workspace_capacity(
    m_cap.to_int64() * n.to_int64() + m_cap.to_int64() * m_cap.to_int64(),
  )
  let basis : Array[Array[Double]] = Array(capacity=m_cap)
  let alphas : Array[Double] = Array(capacity=m_cap)
  let betas : Array[Double] = Array(capacity=m_cap)
  let q0 = fresh_orthogonal_vector(rng, n, basis, 0)
  basis.push(q0)
  let mut m = 0
  let mut beta_prev = 0.0
  let mut max_alpha_seen = 0.0
  let min_check = if n < k + 4 { n } else { k + 4 }
  for j = 0; j < m_cap; j = j + 1 {
    let qj = basis[j]
    let w = op(qj)
    if j > 0 {
      let q_prev = basis[j - 1]
      for i = 0; i < n; i = i + 1 {
        w[i] = w[i] - beta_prev * q_prev[i]
      }
    }
    let alpha = @solve.dot(qj, w)
    if !@solve.is_finite_val(alpha) {
      raise @err.SparseError::UnsupportedMatrix(
        "lanczos: non-finite Rayleigh quotient at step " + j.to_string(),
      )
    }
    for i = 0; i < n; i = i + 1 {
      w[i] = w[i] - alpha * qj[i]
    }
    // Full two-pass reorthogonalization against all prior Lanczos vectors.
    reorthogonalize(w, basis, j + 1)
    let beta = @solve.norm2(w)
    if !@solve.is_finite_val(beta) {
      raise @err.SparseError::UnsupportedMatrix(
        "lanczos: non-finite beta at step " + j.to_string(),
      )
    }
    alphas.push(alpha)
    if Double::abs(alpha) > max_alpha_seen {
      max_alpha_seen = Double::abs(alpha)
    }
    m = j + 1
    // Check early convergence via Ritz residual bounds |beta * z_{m-1, r}|.
    let should_check = m == m_cap ||
      (m >= min_check && (m == k || (m - min_check) % 5 == 0))
    if should_check {
      let (evals, z) = tridiag_sym_eigen(alphas, betas)
      let ord = select_order(evals, which)
      let mut all_conv = true
      for r = 0; r < k; r = r + 1 {
        let idx = ord[r]
        let bound = beta * Double::abs(z[(m - 1) * m + idx])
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
      if all_conv || m == m_cap {
        let vals : Array[Double] = Array(capacity=k)
        let vecs : Array[Array[Double]] = Array(capacity=k)
        for r = 0; r < k; r = r + 1 {
          let idx = ord[r]
          vals.push(evals[idx])
          let v : Array[Double] = Array::make(n, 0.0)
          for p = 0; p < m; p = p + 1 {
            let coef = z[p * m + idx]
            let qp = basis[p]
            for i = 0; i < n; i = i + 1 {
              v[i] = v[i] + coef * qp[i]
            }
          }
          let nv = @solve.norm2(v)
          if nv > 0.0 {
            for i = 0; i < n; i = i + 1 {
              v[i] = v[i] / nv
            }
          }
          vecs.push(v)
        }
        return (vals, vecs, m)
      }
    }
    if m < m_cap {
      let scale = if max_alpha_seen > 0.0 { max_alpha_seen } else { 1.0 }
      if beta <= 1.0e-13 * scale {
        // Invariant subspace reached: restart with a fresh orthogonal vector.
        betas.push(0.0)
        beta_prev = 0.0
        basis.push(fresh_orthogonal_vector(rng, n, basis, m))
      } else {
        betas.push(beta)
        beta_prev = beta
        let q_next : Array[Double] = Array::make(n, 0.0)
        for i = 0; i < n; i = i + 1 {
          q_next[i] = w[i] / beta
        }
        basis.push(q_next)
      }
    }
  }
  ([], [], m)
}

///|
/// Compute `k` extreme eigenpairs of a symmetric sparse matrix `a` using
/// Lanczos iteration with full reorthogonalization.
pub fn lanczos(
  a : @csr.Csr[Double],
  k : Int32,
  which~ : WhichEigen = WhichEigen::LargestAlgebraic,
  max_iter~ : Int32 = 300,
  tol~ : Double = 1.0e-10,
  seed~ : Int32 = 42,
) -> EigenResult raise @err.SparseError {
  if a.nrows() != a.ncols() {
    raise @err.SparseError::NotSquare(a.nrows(), a.ncols())
  }
  @err.check_sparse_shape(a.nrows(), a.ncols())
  let n = a.nrows()
  if k <= 0 || k > n {
    raise @err.SparseError::DimensionMismatch(
      "lanczos: k must be in 1.." + n.to_string() + ", got " + k.to_string(),
    )
  }
  if max_iter < k {
    raise @err.SparseError::DimensionMismatch(
      "lanczos: max_iter must be >= k (" +
      k.to_string() +
      "), got " +
      max_iter.to_string(),
    )
  }
  if !(tol > 0.0) || !@solve.is_finite_val(tol) {
    raise @err.SparseError::DimensionMismatch(
      "lanczos: tol must be positive and finite, got " + tol.to_string(),
    )
  }
  if !@solve.is_finite_vector(a.vals()) {
    raise @err.SparseError::UnsupportedMatrix(
      "lanczos: matrix contains non-finite value",
    )
  }
  if !a.is_symmetric() {
    raise @err.SparseError::UnsupportedMatrix(
      "lanczos: matrix must be symmetric",
    )
  }
  let sf = eigen_auto_scale(eigen_max_abs_vals(a.vals()))
  if sf != 1.0 {
    let r = lanczos(a.scale(sf), k, which~, max_iter~, tol~, seed~)
    let vs : Array[Double] = Array::make(r.values.length(), 0.0)
    for i = 0; i < r.values.length(); i = i + 1 {
      vs[i] = r.values[i] / sf
    }
    let rs : Array[Double] = Array::make(r.residuals.length(), 0.0)
    for i = 0; i < r.residuals.length(); i = i + 1 {
      rs[i] = r.residuals[i] / sf
    }
    return {
      values: vs,
      vectors: r.vectors,
      residuals: rs,
      converged: r.converged,
      iterations: r.iterations,
    }
  }
  let (vals, vecs, iters) = lanczos_core(
    n,
    v => a.spmv(v),
    k,
    which,
    max_iter,
    tol,
    seed,
  )
  let residuals : Array[Double] = Array(capacity=k)
  let mut converged = 0
  for i = 0; i < k; i = i + 1 {
    let r = eigenpair_residual(a, vals[i], vecs[i])
    residuals.push(r)
    let scale = if Double::abs(vals[i]) > 1.0 {
      Double::abs(vals[i])
    } else {
      1.0
    }
    if r <= tol * scale {
      converged = converged + 1
    }
  }
  { values: vals, vectors: vecs, residuals, converged, iterations: iters, }
}

///|
/// Build `B = A - sigma * I` in CSR format, inserting diagonal entries when absent.
fn shift_matrix(a : @csr.Csr[Double], sigma : Double) -> @csr.Csr[Double] {
  let n = a.nrows()
  let rp = a.row_ptr()
  let ci = a.col_idx()
  let va = a.vals()
  let new_rp : Array[Int32] = Array::make(n + 1, 0)
  let new_ci : Array[Int32] = Array(capacity=va.length() + n)
  let new_va : Array[Double] = Array(capacity=va.length() + n)
  for i = 0; i < n; i = i + 1 {
    let mut inserted_diag = false
    for p = rp[i]; p < rp[i + 1]; p = p + 1 {
      let c = ci[p]
      if !inserted_diag && c > i {
        new_ci.push(i)
        new_va.push(-sigma)
        inserted_diag = true
      }
      if c == i {
        new_ci.push(c)
        new_va.push(va[p] - sigma)
        inserted_diag = true
      } else {
        new_ci.push(c)
        new_va.push(va[p])
      }
    }
    if !inserted_diag {
      new_ci.push(i)
      new_va.push(-sigma)
    }
    new_rp[i + 1] = new_ci.length()
  }
  @csr.Csr::new_unchecked(n, n, new_rp, new_ci, new_va)
}

///|
/// Compute the `k` eigenpairs of a symmetric sparse matrix `a` closest to
/// shift `sigma` using shift-and-invert Lanczos backed by AMD-ordered sparse LU.
///
/// Returned eigenpairs are sorted by increasing `|lambda_i - sigma|`.
pub fn lanczos_shift_invert(
  a : @csr.Csr[Double],
  sigma : Double,
  k : Int32,
  max_iter~ : Int32 = 300,
  tol~ : Double = 1.0e-10,
  seed~ : Int32 = 42,
) -> EigenResult raise @err.SparseError {
  if a.nrows() != a.ncols() {
    raise @err.SparseError::NotSquare(a.nrows(), a.ncols())
  }
  @err.check_sparse_shape(a.nrows(), a.ncols())
  let n = a.nrows()
  if k <= 0 || k > n {
    raise @err.SparseError::DimensionMismatch(
      "lanczos_shift_invert: k must be in 1.." +
      n.to_string() +
      ", got " +
      k.to_string(),
    )
  }
  if max_iter < k {
    raise @err.SparseError::DimensionMismatch(
      "lanczos_shift_invert: max_iter must be >= k",
    )
  }
  if !@solve.is_finite_val(sigma) {
    raise @err.SparseError::DimensionMismatch(
      "lanczos_shift_invert: sigma must be finite",
    )
  }
  if !(tol > 0.0) || !@solve.is_finite_val(tol) {
    raise @err.SparseError::DimensionMismatch(
      "lanczos_shift_invert: tol must be positive and finite",
    )
  }
  if !@solve.is_finite_vector(a.vals()) {
    raise @err.SparseError::UnsupportedMatrix(
      "lanczos_shift_invert: matrix contains non-finite value",
    )
  }
  if !a.is_symmetric() {
    raise @err.SparseError::UnsupportedMatrix(
      "lanczos_shift_invert: matrix must be symmetric",
    )
  }
  let sf = eigen_auto_scale(eigen_max_abs_vals(a.vals()))
  if sf != 1.0 {
    let scaled_sigma = sigma * sf
    if @solve.is_finite_val(scaled_sigma) {
      let r = lanczos_shift_invert(
        a.scale(sf),
        scaled_sigma,
        k,
        max_iter~,
        tol~,
        seed~,
      )
      let vs : Array[Double] = Array::make(r.values.length(), 0.0)
      for i = 0; i < r.values.length(); i = i + 1 {
        vs[i] = r.values[i] / sf
      }
      let rs : Array[Double] = Array::make(r.residuals.length(), 0.0)
      for i = 0; i < r.residuals.length(); i = i + 1 {
        rs[i] = r.residuals[i] / sf
      }
      return {
        values: vs,
        vectors: r.vectors,
        residuals: rs,
        converged: r.converged,
        iterations: r.iterations,
      }
    }
  }
  let shifted = shift_matrix(a, sigma)
  let lu = @solve.LuFactor::new_with_amd(shifted)
  let (mu_vals, vecs, iters) = lanczos_core(
    n,
    v => lu.solve(v),
    k,
    WhichEigen::LargestMagnitude,
    max_iter,
    tol,
    seed,
  )
  let pairs : Array[(Double, Array[Double], Double)] = Array(capacity=k)
  for i = 0; i < k; i = i + 1 {
    let mu = mu_vals[i]
    if mu == 0.0 || !@solve.is_finite_val(mu) {
      raise @err.SparseError::SingularPivot(i, mu)
    }
    let lambda = sigma + 1.0 / mu
    let res = eigenpair_residual(a, lambda, vecs[i])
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
  { values, vectors, residuals, converged, iterations: iters, }
}

///|
/// Dominant eigenpair `(lambda, vector, residual, converged)` via power iteration.
pub fn power_iteration(
  a : @csr.Csr[Double],
  max_iter~ : Int32 = 1000,
  tol~ : Double = 1.0e-10,
  seed~ : Int32 = 42,
) -> (Double, Array[Double], Double, Bool) raise @err.SparseError {
  if a.nrows() != a.ncols() {
    raise @err.SparseError::NotSquare(a.nrows(), a.ncols())
  }
  @err.check_sparse_shape(a.nrows(), a.ncols())
  let n = a.nrows()
  if n == 0 {
    raise @err.SparseError::DimensionMismatch(
      "power_iteration: matrix must be non-empty",
    )
  }
  if max_iter <= 0 {
    raise @err.SparseError::DimensionMismatch(
      "power_iteration: max_iter must be positive",
    )
  }
  if !(tol > 0.0) || !@solve.is_finite_val(tol) {
    raise @err.SparseError::DimensionMismatch(
      "power_iteration: tol must be positive and finite",
    )
  }
  if !@solve.is_finite_vector(a.vals()) {
    raise @err.SparseError::UnsupportedMatrix(
      "power_iteration: matrix contains non-finite value",
    )
  }
  let rng = SeedRng::new(seed)
  let mut v : Array[Double] = Array::makei(n, _ => rng.uniform_sym())
  let v0_norm = @solve.norm2(v)
  for i = 0; i < n; i = i + 1 {
    v[i] = v[i] / v0_norm
  }
  let mut lambda = 0.0
  let mut res = 1.0
  for _iter = 1; _iter <= max_iter; _iter = _iter + 1 {
    let w = a.spmv(v)
    let nw = @solve.norm2(w)
    if !@solve.is_finite_val(nw) {
      raise @err.SparseError::UnsupportedMatrix(
        "power_iteration: iterate overflowed floating-point range",
      )
    }
    if nw == 0.0 {
      return (0.0, v, 0.0, true)
    }
    lambda = @solve.dot(v, w)
    let next_v : Array[Double] = Array::make(n, 0.0)
    for i = 0; i < n; i = i + 1 {
      next_v[i] = w[i] / nw
    }
    v = next_v
    res = eigenpair_residual(a, lambda, v)
    let scale = if Double::abs(lambda) > 1.0 {
      Double::abs(lambda)
    } else {
      1.0
    }
    if res <= tol * scale {
      return (lambda, v, res, true)
    }
  }
  let scale = if Double::abs(lambda) > 1.0 { Double::abs(lambda) } else { 1.0 }
  (lambda, v, res, res <= tol * scale)
}

///|
/// Largest absolute stored value of a coefficient array.
fn eigen_max_abs_vals(vals : Array[Double]) -> Double {
  let mut m = 0.0
  for v in vals {
    let a = Double::abs(v)
    if a > m {
      m = a
    }
  }
  m
}

///|
/// Scale factor bringing extreme-magnitude matrices into a safe range.
/// Returns 1.0 when no scaling is needed.
fn eigen_auto_scale(mag : Double) -> Double {
  if mag == 0.0 || (mag >= 1.0e-100 && mag <= 1.0e100) {
    return 1.0
  }
  if mag < 1.0e-100 {
    let mut s = 1.0
    let mut cur = mag
    while cur < 1.0e-100 && cur > 0.0 {
      let f = @solve.SUBNORMAL_SCALE_FACTOR
      s = s * f
      cur = cur * f
    }
    s
  } else {
    1.0 / mag
  }
}
