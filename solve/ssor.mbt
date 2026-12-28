// Symmetric Successive Over-Relaxation (SSOR) preconditioner.
//
// Splits A = D + L + U and builds:
//   M = (1 / (omega * (2 - omega))) * (D + omega * L) * D^-1 * (D + omega * U)
// for relaxation parameter `omega` in (0, 2).
//
// When A is symmetric positive definite and `0 < omega < 2`, M is symmetric
// positive definite and can be used with CG and MINRES as well as BiCGSTAB
// and GMRES.

///|
/// Symmetric Successive Over-Relaxation preconditioner.
#derive(Debug)
pub struct SsorPrecond {
  n : Int32
  omega : Double
  row_ptr : Array[Int32]
  col_idx : Array[Int32]
  vals : Array[Double]
  diag : Array[Double]
  inv_diag : Array[Double]
}

///|
/// Construct an SSOR preconditioner for square matrix `a` with relaxation
/// parameter `omega` in `(0.0, 2.0)` (default `1.0`, symmetric Gauss-Seidel).
pub fn SsorPrecond::new(
  a : @csr.Csr[Double],
  omega~ : Double = 1.0,
) -> SsorPrecond raise @err.SparseError {
  if a.nrows() != a.ncols() {
    raise @err.SparseError::NotSquare(a.nrows(), a.ncols())
  }
  @err.check_sparse_shape(a.nrows(), a.ncols())
  if !(omega > 0.0 && omega < 2.0) || !is_finite_val(omega) {
    raise @err.SparseError::DimensionMismatch(
      "SsorPrecond::new: omega must be finite and strictly in (0, 2), got " +
      omega.to_string(),
    )
  }
  let n = a.nrows()
  let rp = a.row_ptr()
  let ci = a.col_idx()
  let va = a.vals()
  if !is_finite_vector(va) {
    raise @err.SparseError::UnsupportedMatrix(
      "SsorPrecond::new: matrix contains non-finite value",
    )
  }
  let diag = a.diagonal()
  let inv_diag : Array[Double] = Array::make(n, 0.0)
  for i = 0; i < n; i = i + 1 {
    if diag[i] == 0.0 {
      raise @err.SparseError::SingularPivot(i, diag[i])
    }
    let inv = 1.0 / diag[i]
    if !is_finite_val(inv) {
      raise @err.SparseError::UnsupportedMatrix(
        "SsorPrecond::new: diagonal reciprocal exceeds floating-point range",
      )
    }
    inv_diag[i] = inv
  }
  { n, omega, row_ptr: rp, col_idx: ci, vals: va, diag, inv_diag, }
}

///|
/// Relaxation parameter `omega`.
pub fn SsorPrecond::omega(self : SsorPrecond) -> Double {
  self.omega
}

///|
/// Apply `z = M^-1 r = omega * (2 - omega) * (D + omega * U)^-1 D (D + omega * L)^-1 r`.
pub fn SsorPrecond::apply(
  self : SsorPrecond,
  r : Array[Double],
) -> Array[Double] raise @err.SparseError {
  if r.length() != self.n {
    raise @err.SparseError::DimensionMismatch(
      "SsorPrecond::apply: r has length " +
      r.length().to_string() +
      ", expected " +
      self.n.to_string(),
    )
  }
  if !is_finite_vector(r) {
    raise @err.SparseError::UnsupportedMatrix(
      "SsorPrecond::apply: input vector contains non-finite value",
    )
  }
  let n = self.n
  if n == 0 {
    return []
  }
  let rp = self.row_ptr
  let ci = self.col_idx
  let va = self.vals
  let diag = self.diag
  let inv_d = self.inv_diag
  let w = self.omega
  // 1. Forward sweep: (D + w L) y = r.
  let y : Array[Double] = Array::make(n, 0.0)
  for i = 0; i < n; i = i + 1 {
    let mut acc = r[i]
    for p = rp[i]; p < rp[i + 1]; p = p + 1 {
      let j = ci[p]
      if j >= i {
        break
      }
      acc = acc - w * va[p] * y[j]
    }
    y[i] = acc * inv_d[i]
  }
  // 2. Backward sweep: (D + w U) z = D y, scaled by w * (2 - w).
  let z : Array[Double] = Array::make(n, 0.0)
  let scale = w * (2.0 - w)
  for ii = 0; ii < n; ii = ii + 1 {
    let i = n - 1 - ii
    let mut acc = diag[i] * y[i]
    for p = rp[i + 1] - 1; p >= rp[i]; p = p - 1 {
      let j = ci[p]
      if j <= i {
        break
      }
      acc = acc - w * va[p] * z[j]
    }
    z[i] = acc * inv_d[i]
  }
  for i = 0; i < n; i = i + 1 {
    z[i] = z[i] * scale
  }
  if !is_finite_vector(z) {
    raise @err.SparseError::UnsupportedMatrix(
      "SsorPrecond::apply: non-finite result",
    )
  }
  z
}
