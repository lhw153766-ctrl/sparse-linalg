// Nonsymmetric sparse eigenvalue solver using full-reorthogonalized Arnoldi
// with EISPACK `hqr2` real upper-Hessenberg Schur decomposition and
// quasi-triangular eigenvector back-substitution.
//
// Computes real and complex-conjugate eigenpairs of general square sparse
// matrices (e.g., advection-diffusion operators, directed graph Laplacians,
// and Markov/Google transition matrices).

///|
/// Selection mode for nonsymmetric eigenvalues.
#derive(Debug, Eq)
pub(all) enum WhichNonsym {
  /// Largest eigenvalues by modulus `|lambda|`.
  LargestMagnitude
  /// Largest eigenvalues by real part `Re(lambda)`.
  LargestReal
  /// Smallest eigenvalues by real part `Re(lambda)`.
  SmallestReal
}

///|
/// A complex eigenvalue `re + im * i`.
#derive(Debug)
pub(all) struct ComplexEigen {
  re : Double
  im : Double
}

///|
/// Modulus `|re + im * i|`.
pub fn ComplexEigen::abs(self : ComplexEigen) -> Double {
  @solve.hypot(self.re, self.im)
}

///|
/// Result of a nonsymmetric Arnoldi eigenvalue computation.
#derive(Debug)
pub(all) struct NonsymEigenResult {
  /// Computed eigenvalues ordered according to `which`.
  values : Array[ComplexEigen]
  /// Real parts of unit eigenvectors (`||v_re||^2 + ||v_im||^2 = 1`).
  vectors_re : Array[Array[Double]]
  /// Imaginary parts of unit eigenvectors.
  vectors_im : Array[Array[Double]]
  /// True residual norms `||A v - lambda v||_2`.
  residuals : Array[Double]
  /// Number of returned eigenpairs meeting `tol`.
  converged : Int32
  /// Total Arnoldi matrix-vector products performed.
  iterations : Int32
}

///|
/// Compute the real Schur decomposition `H_orig * Z = Z * T` of an `n_in x n_in`
/// real upper-Hessenberg matrix `h_in` via EISPACK `hqr2` double-shift QR.
///
/// Returns `(T, Z, eigs_re, eigs_im)` where `T` is real quasi-upper-triangular
/// (1x1 blocks for real eigenvalues, 2x2 blocks for complex-conjugate pairs)
/// and `Z` is orthogonal.
fn hessenberg_schur(
  h_in : Array[Double],
  n_in : Int32,
) -> (Array[Double], Array[Double], Array[Double], Array[Double]) raise @err.SparseError {
  if n_in == 0 {
    return ([], [], [], [])
  }
  let h = h_in.copy()
  let z : Array[Double] = Array::make(n_in * n_in, 0.0)
  for i = 0; i < n_in; i = i + 1 {
    z[i * n_in + i] = 1.0
  }
  let wr : Array[Double] = Array::make(n_in, 0.0)
  let wi : Array[Double] = Array::make(n_in, 0.0)
  let stride = n_in
  let mut norm = 0.0
  for i = 0; i < n_in; i = i + 1 {
    let sj = if i > 0 { i - 1 } else { 0 }
    for j = sj; j < n_in; j = j + 1 {
      norm = norm + Double::abs(h[i * stride + j])
    }
  }
  let eps = 2.220446049250313e-16
  let mut n = n_in - 1
  let mut t = 0.0
  let mut total_its = 0
  let max_total_its = 60 * n_in + 60
  while n >= 0 {
    let mut its = 0
    while true {
      let mut l = n
      while l > 0 {
        let mut s = Double::abs(h[(l - 1) * stride + (l - 1)]) +
          Double::abs(h[l * stride + l])
        if s == 0.0 {
          s = norm
        }
        if Double::abs(h[l * stride + (l - 1)]) <= eps * s {
          h[l * stride + (l - 1)] = 0.0
          break
        }
        l = l - 1
      }
      let x = h[n * stride + n]
      if l == n {
        h[n * stride + n] = x + t
        wr[n] = x + t
        wi[n] = 0.0
        n = n - 1
        break
      }
      let y = h[(n - 1) * stride + (n - 1)]
      let mut w = h[n * stride + (n - 1)] * h[(n - 1) * stride + n]
      if l == n - 1 {
        let p = 0.5 * (y - x)
        let q = p * p + w
        let zz = Double::sqrt(Double::abs(q))
        let x_shifted = x + t
        if q >= 0.0 {
          // Two real eigenvalues: apply a Givens rotation to triangularize.
          let z_signed = if p >= 0.0 { p + zz } else { p - zz }
          wr[n - 1] = x_shifted + z_signed
          wr[n] = if z_signed != 0.0 {
            x_shifted - w / z_signed
          } else {
            wr[n - 1]
          }
          wi[n - 1] = 0.0
          wi[n] = 0.0
          let xx = h[n * stride + (n - 1)]
          let s_mag = Double::abs(xx) + Double::abs(z_signed)
          if s_mag > 0.0 {
            let pp = xx / s_mag
            let qq = z_signed / s_mag
            let rr = @solve.hypot(pp, qq)
            let cs = qq / rr
            let sn = pp / rr
            // Wait: standard EISPACK hqr2 real 2x2 triangularization:
            // rotate rows (n-1, n) from left and cols (n-1, n) from right.
            for j = n - 1; j < n_in; j = j + 1 {
              let a1 = h[(n - 1) * stride + j]
              let a2 = h[n * stride + j]
              h[(n - 1) * stride + j] = cs * a1 + sn * a2
              h[n * stride + j] = -sn * a1 + cs * a2
            }
            for i = 0; i <= n; i = i + 1 {
              let a1 = h[i * stride + (n - 1)]
              let a2 = h[i * stride + n]
              h[i * stride + (n - 1)] = cs * a1 + sn * a2
              h[i * stride + n] = -sn * a1 + cs * a2
            }
            for i = 0; i < n_in; i = i + 1 {
              let z1 = z[i * stride + (n - 1)]
              let z2 = z[i * stride + n]
              z[i * stride + (n - 1)] = cs * z1 + sn * z2
              z[i * stride + n] = -sn * z1 + cs * z2
            }
          }
          h[n * stride + (n - 1)] = 0.0
          h[(n - 1) * stride + (n - 1)] = wr[n - 1]
          h[n * stride + n] = wr[n]
        } else {
          // Complex conjugate pair: keep 2x2 real Schur block in place.
          h[(n - 1) * stride + (n - 1)] = y + t
          h[n * stride + n] = x + t
          wr[n - 1] = x_shifted + p
          wr[n] = x_shifted + p
          wi[n - 1] = zz
          wi[n] = -zz
        }
        n = n - 2
        break
      }
      if total_its >= max_total_its {
        raise @err.SparseError::NotConverged(total_its, norm)
      }
      let mut shift_x = x
      let mut shift_y = y
      if its == 10 || its == 20 {
        t = t + shift_x
        for i = 0; i <= n; i = i + 1 {
          h[i * stride + i] = h[i * stride + i] - shift_x
        }
        let s = Double::abs(h[n * stride + (n - 1)]) +
          Double::abs(h[(n - 1) * stride + (n - 2)])
        shift_x = 0.75 * s
        shift_y = shift_x
        w = -0.4375 * s * s
      }
      its = its + 1
      total_its = total_its + 1
      let mut m = n - 2
      let mut p = 0.0
      let mut q = 0.0
      let mut r = 0.0
      while m >= l {
        let zz = h[m * stride + m]
        r = shift_x - zz
        let s = shift_y - zz
        p = (r * s - w) / h[(m + 1) * stride + m] + h[m * stride + (m + 1)]
        q = h[(m + 1) * stride + (m + 1)] - zz - r - s
        r = h[(m + 2) * stride + (m + 1)]
        let sc = Double::abs(p) + Double::abs(q) + Double::abs(r)
        if sc > 0.0 {
          p = p / sc
          q = q / sc
          r = r / sc
        }
        if m == l {
          break
        }
        let lhs = Double::abs(h[m * stride + (m - 1)]) *
          (Double::abs(q) + Double::abs(r))
        let rhs = eps *
          Double::abs(p) *
          (
            Double::abs(h[(m - 1) * stride + (m - 1)]) +
            Double::abs(zz) +
            Double::abs(h[(m + 1) * stride + (m + 1)])
          )
        if lhs <= rhs {
          break
        }
        m = m - 1
      }
      for i = m + 2; i <= n; i = i + 1 {
        h[i * stride + (i - 2)] = 0.0
        if i != m + 2 {
          h[i * stride + (i - 3)] = 0.0
        }
      }
      for k = m; k < n; k = k + 1 {
        let not_last = k != n - 1
        if k != m {
          p = h[k * stride + (k - 1)]
          q = h[(k + 1) * stride + (k - 1)]
          r = if not_last { h[(k + 2) * stride + (k - 1)] } else { 0.0 }
        }
        let x_mag = Double::abs(p) + Double::abs(q) + Double::abs(r)
        if x_mag == 0.0 {
          continue
        }
        p = p / x_mag
        q = q / x_mag
        r = r / x_mag
        let s_raw = Double::sqrt(p * p + q * q + r * r)
        let s = if p < 0.0 { -s_raw } else { s_raw }
        if k != m {
          h[k * stride + (k - 1)] = -s * x_mag
          h[(k + 1) * stride + (k - 1)] = 0.0
          if not_last {
            h[(k + 2) * stride + (k - 1)] = 0.0
          }
        } else if l != m {
          h[k * stride + (k - 1)] = -h[k * stride + (k - 1)]
        }
        p = p + s
        let x_div = p / s
        let y_div = q / s
        let z_div = r / s
        q = q / p
        r = r / p
        // Row modification across ALL columns j = k..n_in-1 (preserves upper Schur blocks).
        for j = k; j < n_in; j = j + 1 {
          let mut sum = h[k * stride + j] + q * h[(k + 1) * stride + j]
          if not_last {
            sum = sum + r * h[(k + 2) * stride + j]
            h[(k + 2) * stride + j] = h[(k + 2) * stride + j] - sum * z_div
          }
          h[(k + 1) * stride + j] = h[(k + 1) * stride + j] - sum * y_div
          h[k * stride + j] = h[k * stride + j] - sum * x_div
        }
        // Column modification across rows 0..min(k+3, n).
        let end_i = if k + 3 < n { k + 3 } else { n }
        for i = 0; i <= end_i; i = i + 1 {
          let mut sum = x_div * h[i * stride + k] +
            y_div * h[i * stride + (k + 1)]
          if not_last {
            sum = sum + z_div * h[i * stride + (k + 2)]
            h[i * stride + (k + 2)] = h[i * stride + (k + 2)] - sum * r
          }
          h[i * stride + (k + 1)] = h[i * stride + (k + 1)] - sum * q
          h[i * stride + k] = h[i * stride + k] - sum
        }
        // Accumulate orthogonal Schur vectors Z.
        for i = 0; i < n_in; i = i + 1 {
          let mut sum = x_div * z[i * stride + k] +
            y_div * z[i * stride + (k + 1)]
          if not_last {
            sum = sum + z_div * z[i * stride + (k + 2)]
            z[i * stride + (k + 2)] = z[i * stride + (k + 2)] - sum * r
          }
          z[i * stride + (k + 1)] = z[i * stride + (k + 1)] - sum * q
          z[i * stride + k] = z[i * stride + k] - sum
        }
      }
    }
  }
  let _ = t
  (h, z, wr, wi)
}

///|
/// Complex division `(ar + ai * i) / (br + bi * i)`.
fn cdiv(ar : Double, ai : Double, br : Double, bi : Double) -> (Double, Double) {
  let ab_r = Double::abs(br)
  let ab_i = Double::abs(bi)
  if ab_r == 0.0 && ab_i == 0.0 {
    return (0.0, 0.0)
  }
  if ab_r >= ab_i {
    let s = bi / br
    let d = br + s * bi
    ((ar + s * ai) / d, (ai - s * ar) / d)
  } else {
    let s = br / bi
    let d = bi + s * br
    ((s * ar + ai) / d, (s * ai - ar) / d)
  }
}

///|
/// Solve a 2x2 complex linear system `A x = rhs` via 2x2 Cramer's rule with
/// tiny-determinant regularization.
fn csolve2x2(
  a00r : Double,
  a00i : Double,
  a01r : Double,
  a01i : Double,
  a10r : Double,
  a10i : Double,
  a11r : Double,
  a11i : Double,
  b0r : Double,
  b0i : Double,
  b1r : Double,
  b1i : Double,
) -> (Double, Double, Double, Double) {
  let dr = a00r * a11r - a00i * a11i - (a01r * a10r - a01i * a10i)
  let di = a00r * a11i + a00i * a11r - (a01r * a10i + a01i * a10r)
  let n0r = b0r * a11r - b0i * a11i - (a01r * b1r - a01i * b1i)
  let n0i = b0r * a11i + b0i * a11r - (a01r * b1i + a01i * b1r)
  let n1r = a00r * b1r - a00i * b1i - (b0r * a10r - b0i * a10i)
  let n1i = a00r * b1i + a00i * b1r - (b0r * a10i + b0i * a10r)
  let (x0r, x0i) = cdiv(n0r, n0i, dr, di)
  let (x1r, x1i) = cdiv(n1r, n1i, dr, di)
  (x0r, x0i, x1r, x1i)
}

///|
/// Compute the complex eigenvector `(y_re, y_im)` of real quasi-upper-triangular
/// Schur matrix `t` corresponding to eigenvalue index `idx` (where `idx` is
/// either a 1x1 real block or the first/second row of a 2x2 complex block).
fn schur_eigenvector(
  t : Array[Double],
  m : Int32,
  wr : Array[Double],
  wi : Array[Double],
  idx : Int32,
) -> (Array[Double], Array[Double]) {
  let lam_r = wr[idx]
  let lam_i = wi[idx]
  let yr : Array[Double] = Array::make(m, 0.0)
  let yi : Array[Double] = Array::make(m, 0.0)
  let eps = 2.220446049250313e-16
  let mut t_norm = 0.0
  for x in t {
    t_norm = t_norm + Double::abs(x)
  }
  let smin = eps * (if t_norm > 0.0 { t_norm } else { 1.0 })
  let mut top = idx
  if lam_i == 0.0 {
    yr[idx] = 1.0
    top = idx - 1
  } else {
    // Identify whether idx is the top or bottom row of the 2x2 block.
    let p = if idx > 0 && Double::abs(t[idx * m + (idx - 1)]) > 0.0 {
      idx - 1
    } else {
      idx
    }
    let a = t[p * m + (p + 1)]
    let b = t[p * m + p] - lam_r
    let c = -lam_i
    if @solve.hypot(a, 0.0) >= @solve.hypot(b, c) {
      yr[p] = a
      yi[p] = 0.0
      yr[p + 1] = -b
      yi[p + 1] = -c
    } else {
      let d = t[(p + 1) * m + p]
      yr[p] = t[(p + 1) * m + (p + 1)] - lam_r
      yi[p] = -lam_i
      yr[p + 1] = -d
      yi[p + 1] = 0.0
    }
    top = p - 1
  }
  // Back-substitute over upper 1x1 and 2x2 diagonal blocks.
  let mut i = top
  while i >= 0 {
    let is_2x2 = i > 0 && Double::abs(t[i * m + (i - 1)]) > 0.0
    if !is_2x2 {
      let mut rr = 0.0
      let mut ri = 0.0
      let base = i * m
      for j = i + 1; j < m; j = j + 1 {
        rr = rr - t[base + j] * yr[j]
        ri = ri - t[base + j] * yi[j]
      }
      let mut dr = t[base + i] - lam_r
      let di = -lam_i
      if @solve.hypot(dr, di) < smin {
        dr = smin
      }
      let (xr, xi) = cdiv(rr, ri, dr, di)
      yr[i] = xr
      yi[i] = xi
      i = i - 1
    } else {
      let i0 = i - 1
      let i1 = i
      let mut b0r = 0.0
      let mut b0i = 0.0
      let mut b1r = 0.0
      let mut b1i = 0.0
      for j = i + 1; j < m; j = j + 1 {
        b0r = b0r - t[i0 * m + j] * yr[j]
        b0i = b0i - t[i0 * m + j] * yi[j]
        b1r = b1r - t[i1 * m + j] * yr[j]
        b1i = b1i - t[i1 * m + j] * yi[j]
      }
      let (x0r, x0i, x1r, x1i) = csolve2x2(
        t[i0 * m + i0] - lam_r,
        -lam_i,
        t[i0 * m + i1],
        0.0,
        t[i1 * m + i0],
        0.0,
        t[i1 * m + i1] - lam_r,
        -lam_i,
        b0r,
        b0i,
        b1r,
        b1i,
      )
      yr[i0] = x0r
      yi[i0] = x0i
      yr[i1] = x1r
      yi[i1] = x1i
      i = i - 2
    }
  }
  (yr, yi)
}

///|
/// Order indices according to `which`.
fn select_nonsym_order(
  wr : Array[Double],
  wi : Array[Double],
  which : WhichNonsym,
) -> Array[Int32] {
  let idx : Array[Int32] = Array::makei(wr.length(), i => i)
  match which {
    LargestMagnitude =>
      idx.sort_by((i, j) => {
        @solve.hypot(wr[j], wi[j]).compare(@solve.hypot(wr[i], wi[i]))
      })
    LargestReal => idx.sort_by((i, j) => wr[j].compare(wr[i]))
    SmallestReal => idx.sort_by((i, j) => wr[i].compare(wr[j]))
  }
  idx
}

///|
/// Compute the true residual norm `||A v - lambda v||_2` for a complex pair.
fn complex_residual(
  a : @csr.Csr[Double],
  lam_r : Double,
  lam_i : Double,
  vr : Array[Double],
  vi : Array[Double],
) -> Double raise @err.SparseError {
  let avr = a.spmv(vr)
  let avi = a.spmv(vi)
  let mut sq = 0.0
  for i = 0; i < vr.length(); i = i + 1 {
    let dr = avr[i] - (lam_r * vr[i] - lam_i * vi[i])
    let di = avi[i] - (lam_r * vi[i] + lam_i * vr[i])
    sq = sq + dr * dr + di * di
  }
  Double::sqrt(sq)
}

///|
/// Compute `k` eigenpairs of a general nonsymmetric square sparse matrix `a`
/// via full-reorthogonalized Arnoldi (with optional explicit restarts).
pub fn arnoldi_eigen(
  a : @csr.Csr[Double],
  k : Int32,
  which~ : WhichNonsym = WhichNonsym::LargestMagnitude,
  krylov_dim~ : Int32 = 0,
  max_restarts~ : Int32 = 10,
  tol~ : Double = 1.0e-10,
  seed~ : Int32 = 42,
) -> NonsymEigenResult raise @err.SparseError {
  if a.nrows() != a.ncols() {
    raise @err.SparseError::NotSquare(a.nrows(), a.ncols())
  }
  @err.check_sparse_shape(a.nrows(), a.ncols())
  let n = a.nrows()
  if k <= 0 || k > n {
    raise @err.SparseError::DimensionMismatch(
      "arnoldi_eigen: k must be in 1.." +
      n.to_string() +
      ", got " +
      k.to_string(),
    )
  }
  if !(tol > 0.0) || !@solve.is_finite_val(tol) {
    raise @err.SparseError::DimensionMismatch(
      "arnoldi_eigen: tol must be positive and finite",
    )
  }
  if !@solve.is_finite_vector(a.vals()) {
    raise @err.SparseError::UnsupportedMatrix(
      "arnoldi_eigen: matrix contains non-finite value",
    )
  }
  let sf = eigen_auto_scale(eigen_max_abs_vals(a.vals()))
  if sf != 1.0 {
    let r = arnoldi_eigen(
      a.scale(sf),
      k,
      which~,
      krylov_dim~,
      max_restarts~,
      tol~,
      seed~,
    )
    let values : Array[ComplexEigen] = Array::makei(r.values.length(), i => {
      re: r.values[i].re / sf,
      im: r.values[i].im / sf,
    })
    let res : Array[Double] = Array::makei(r.residuals.length(), i => {
      r.residuals[i] / sf
    })
    return {
      values,
      vectors_re: r.vectors_re,
      vectors_im: r.vectors_im,
      residuals: res,
      converged: r.converged,
      iterations: r.iterations,
    }
  }
  let default_m = if 2 * k + 16 > 30 { 2 * k + 16 } else { 30 }
  let requested_m = if krylov_dim > 0 { krylov_dim } else { default_m }
  let m_cap = if requested_m < k {
    k
  } else if requested_m > n {
    n
  } else {
    requested_m
  }
  let restarts = if max_restarts < 1 { 1 } else { max_restarts }
  @err.check_workspace_capacity(
    m_cap.to_int64() * n.to_int64() + 2L * m_cap.to_int64() * m_cap.to_int64(),
  )
  let rng = SeedRng::new(seed)
  let mut v0 : Array[Double] = Array::makei(n, _ => rng.uniform_sym())
  let nv0 = @solve.norm2(v0)
  for i = 0; i < n; i = i + 1 {
    v0[i] = v0[i] / nv0
  }
  let mut best_values : Array[ComplexEigen] = []
  let mut best_vr : Array[Array[Double]] = []
  let mut best_vi : Array[Array[Double]] = []
  let mut best_res : Array[Double] = []
  let mut best_conv = -1
  let mut best_res_sum = 1.0e300
  let mut total_matvecs = 0
  for _cycle = 0; _cycle < restarts; _cycle = _cycle + 1 {
    let basis : Array[Array[Double]] = Array(capacity=m_cap)
    let h_full : Array[Double] = Array::make(m_cap * m_cap, 0.0)
    basis.push(v0)
    let mut m = 0
    for j = 0; j < m_cap; j = j + 1 {
      let w = a.spmv(basis[j])
      total_matvecs = total_matvecs + 1
      // Two-pass Classical Gram-Schmidt orthogonalization.
      for _pass = 0; _pass < 2; _pass = _pass + 1 {
        for i = 0; i <= j; i = i + 1 {
          let proj = @solve.dot(basis[i], w)
          h_full[i * m_cap + j] = h_full[i * m_cap + j] + proj
          let bi = basis[i]
          for r = 0; r < n; r = r + 1 {
            w[r] = w[r] - proj * bi[r]
          }
        }
      }
      let h_next = @solve.norm2(w)
      if !@solve.is_finite_val(h_next) {
        raise @err.SparseError::UnsupportedMatrix(
          "arnoldi_eigen: iterate overflowed floating-point range",
        )
      }
      m = j + 1
      if m < m_cap {
        // Breakdown test must be relative to the current Hessenberg norm (no
        // +1.0 floor), otherwise tiny-scale matrices are misclassified as an
        // invariant subspace and their subdiagonal is zeroed.
        let h_norm = @solve.norm2(h_full)
        let h_tol = if h_norm > 0.0 { 1.0e-13 * h_norm } else { 0.0 }
        if h_next <= h_tol {
          basis.push(fresh_orthogonal_vector(rng, n, basis, m))
          h_full[m * m_cap + j] = 0.0
        } else {
          h_full[m * m_cap + j] = h_next
          let qn : Array[Double] = Array::makei(n, r => w[r] / h_next)
          basis.push(qn)
        }
      }
    }
    // Extract compact m x m Hessenberg block.
    let hm : Array[Double] = Array::make(m * m, 0.0)
    for i = 0; i < m; i = i + 1 {
      for j = 0; j < m; j = j + 1 {
        hm[i * m + j] = h_full[i * m_cap + j]
      }
    }
    let (schur_t, schur_z, wr, wi) = hessenberg_schur(hm, m)
    let ord = select_nonsym_order(wr, wi, which)
    let values : Array[ComplexEigen] = Array(capacity=k)
    let vecs_re : Array[Array[Double]] = Array(capacity=k)
    let vecs_im : Array[Array[Double]] = Array(capacity=k)
    let residuals : Array[Double] = Array(capacity=k)
    let mut converged = 0
    let mut res_sum = 0.0
    for idx_k = 0; idx_k < k; idx_k = idx_k + 1 {
      let eig_idx = ord[idx_k]
      let lr = wr[eig_idx]
      let li = wi[eig_idx]
      let (yr, yi) = schur_eigenvector(schur_t, m, wr, wi, eig_idx)
      // Transform y -> Z y -> V_m (Z y).
      let zr : Array[Double] = Array::make(m, 0.0)
      let zi : Array[Double] = Array::make(m, 0.0)
      for i = 0; i < m; i = i + 1 {
        let mut ar = 0.0
        let mut ai = 0.0
        let base = i * m
        for j = 0; j < m; j = j + 1 {
          ar = ar + schur_z[base + j] * yr[j]
          ai = ai + schur_z[base + j] * yi[j]
        }
        zr[i] = ar
        zi[i] = ai
      }
      let vr : Array[Double] = Array::make(n, 0.0)
      let vi : Array[Double] = Array::make(n, 0.0)
      for p = 0; p < m; p = p + 1 {
        let bp = basis[p]
        let cr = zr[p]
        let ci = zi[p]
        for r = 0; r < n; r = r + 1 {
          vr[r] = vr[r] + cr * bp[r]
          vi[r] = vi[r] + ci * bp[r]
        }
      }
      let vnorm = @solve.hypot(@solve.norm2(vr), @solve.norm2(vi))
      if vnorm > 0.0 {
        for r = 0; r < n; r = r + 1 {
          vr[r] = vr[r] / vnorm
          vi[r] = vi[r] / vnorm
        }
      }
      let res = complex_residual(a, lr, li, vr, vi)
      let scale = @solve.hypot(lr, li)
      let tol_scale = if scale > 1.0 { scale } else { 1.0 }
      if res <= tol * tol_scale {
        converged = converged + 1
      }
      res_sum = res_sum + res
      values.push({ re: lr, im: li, })
      vecs_re.push(vr)
      vecs_im.push(vi)
      residuals.push(res)
    }
    if converged > best_conv ||
      (converged == best_conv && res_sum < best_res_sum) {
      best_values = values
      best_vr = vecs_re
      best_vi = vecs_im
      best_res = residuals
      best_conv = converged
      best_res_sum = res_sum
    }
    if converged == k || m == n {
      break
    }
    // Explicit restart from a normalized combination of desired Ritz vectors.
    let next_v0 : Array[Double] = Array::make(n, 0.0)
    for idx_k = 0; idx_k < k; idx_k = idx_k + 1 {
      let wgt = if residuals[idx_k] > tol { 2.0 } else { 1.0 }
      let vr = vecs_re[idx_k]
      let vi = vecs_im[idx_k]
      for r = 0; r < n; r = r + 1 {
        next_v0[r] = next_v0[r] + wgt * (vr[r] + 0.37 * vi[r])
      }
    }
    let nv = @solve.norm2(next_v0)
    if nv <= 1.0e-15 || !@solve.is_finite_val(nv) {
      break
    }
    for r = 0; r < n; r = r + 1 {
      next_v0[r] = next_v0[r] / nv
    }
    v0 = next_v0
  }
  {
    values: best_values,
    vectors_re: best_vr,
    vectors_im: best_vi,
    residuals: best_res,
    converged: best_conv,
    iterations: total_matvecs,
  }
}
