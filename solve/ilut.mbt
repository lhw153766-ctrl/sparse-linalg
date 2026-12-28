// Incomplete Cholesky IC(0) and dual-threshold ILUT(p, tau) preconditioners.
//
// IC(0) preserves the lower-triangular sparsity pattern of a symmetric positive
// definite matrix and produces a symmetric preconditioner suitable for CG and
// MINRES.
//
// ILUT(p, tau) follows Saad, "Iterative Methods for Sparse Linear Systems",
// Algorithm 10.6: during row-wise Gaussian elimination, small entries below
// `drop_tol * ||row_i||_2` are dropped and at most `fill` largest entries are
// retained in each row of L and strictly upper U (the diagonal of U is always
// kept).

///|
/// Zero-fill incomplete Cholesky preconditioner `M = L L^T`.
///
/// `L` is stored row-by-row in CSR format containing only the lower triangle,
/// with the diagonal `L[i, i]` as the last entry in each row.
#derive(Debug)
pub struct Ic0Precond {
  n : Int32
  row_ptr : Array[Int32]
  col_idx : Array[Int32]
  vals : Array[Double]
}

///|
/// Compute the IC(0) factorization of a symmetric matrix `a + shift * I`.
///
/// Raises `NotPositiveDefinite` if any pivot becomes non-positive.
pub fn Ic0Precond::new(
  a : @csr.Csr[Double],
  shift~ : Double = 0.0,
) -> Ic0Precond raise @err.SparseError {
  if a.nrows() != a.ncols() {
    raise @err.SparseError::NotSquare(a.nrows(), a.ncols())
  }
  @err.check_sparse_shape(a.nrows(), a.ncols())
  if !(shift >= 0.0) || !is_finite_val(shift) {
    raise @err.SparseError::DimensionMismatch(
      "Ic0Precond::new: shift must be non-negative and finite, got " +
      shift.to_string(),
    )
  }
  if !is_finite_vector(a.vals()) {
    raise @err.SparseError::UnsupportedMatrix(
      "Ic0Precond::new: matrix contains non-finite value",
    )
  }
  if !a.is_symmetric() {
    raise @err.SparseError::UnsupportedMatrix(
      "Ic0Precond::new: matrix must be symmetric",
    )
  }
  let n = a.nrows()
  if n == 0 {
    return { n: 0, row_ptr: [0], col_idx: [], vals: [], }
  }
  let arp = a.row_ptr()
  let aci = a.col_idx()
  let ava = a.vals()
  // Extract lower-triangular CSR pattern with mandatory diagonal in each row.
  let row_ptr : Array[Int32] = Array::make(n + 1, 0)
  let col_idx : Array[Int32] = []
  let vals : Array[Double] = []
  for i = 0; i < n; i = i + 1 {
    let mut has_diag = false
    for k = arp[i]; k < arp[i + 1]; k = k + 1 {
      let j = aci[k]
      if j < i {
        col_idx.push(j)
        vals.push(ava[k])
      } else if j == i {
        has_diag = true
        col_idx.push(i)
        vals.push(ava[k] + shift)
        break
      } else {
        break
      }
    }
    if !has_diag {
      raise @err.SparseError::UnsupportedMatrix(
        "Ic0Precond::new: row " + i.to_string() + " has no diagonal entry",
      )
    }
    row_ptr[i + 1] = col_idx.length()
  }
  // Row-by-row incomplete Cholesky with two-pointer sparse inner products.
  for i = 0; i < n; i = i + 1 {
    let r_start = row_ptr[i]
    let r_diag = row_ptr[i + 1] - 1
    for p = r_start; p < r_diag; p = p + 1 {
      let j = col_idx[p]
      let j_start = row_ptr[j]
      let j_diag = row_ptr[j + 1] - 1
      let mut acc = vals[p]
      // Merge common columns m < j of rows i and j.
      let mut pi = r_start
      let mut pj = j_start
      while pi < p && pj < j_diag {
        let ci = col_idx[pi]
        let cj = col_idx[pj]
        if ci == cj {
          acc = acc - vals[pi] * vals[pj]
          pi = pi + 1
          pj = pj + 1
        } else if ci < cj {
          pi = pi + 1
        } else {
          pj = pj + 1
        }
      }
      let ljj = vals[j_diag]
      vals[p] = acc / ljj
    }
    let mut d = vals[r_diag]
    for p = r_start; p < r_diag; p = p + 1 {
      d = d - vals[p] * vals[p]
    }
    if !(d > 0.0) || !is_finite_val(d) {
      raise @err.SparseError::NotPositiveDefinite(i, d)
    }
    vals[r_diag] = Double::sqrt(d)
  }
  if !is_finite_vector(vals) {
    raise @err.SparseError::UnsupportedMatrix(
      "Ic0Precond::new: factorization overflowed floating-point range",
    )
  }
  { n, row_ptr, col_idx, vals, }
}

///|
/// Number of stored entries in the lower-triangular factor `L`.
pub fn Ic0Precond::nnz(self : Ic0Precond) -> Int32 {
  self.vals.length()
}

///|
/// Apply `z = (L L^T)^-1 r` via forward and backward triangular solves.
pub fn Ic0Precond::apply(
  self : Ic0Precond,
  r : Array[Double],
) -> Array[Double] raise @err.SparseError {
  let n = self.n
  if r.length() != n {
    raise @err.SparseError::DimensionMismatch(
      "Ic0Precond::apply: r has length " +
      r.length().to_string() +
      ", expected " +
      n.to_string(),
    )
  }
  if !is_finite_vector(r) {
    raise @err.SparseError::UnsupportedMatrix(
      "Ic0Precond::apply: right-hand side contains non-finite value",
    )
  }
  if n == 0 {
    return []
  }
  let rp = self.row_ptr
  let ci = self.col_idx
  let va = self.vals
  // Forward solve L y = r.
  let z : Array[Double] = Array::make(n, 0.0)
  for i = 0; i < n; i = i + 1 {
    let start = rp[i]
    let diag = rp[i + 1] - 1
    let mut acc = r[i]
    for p = start; p < diag; p = p + 1 {
      acc = acc - va[p] * z[ci[p]]
    }
    z[i] = acc / va[diag]
  }
  // Backward solve L^T x = y (row i of L is column i of L^T).
  for i = n - 1; i >= 0; i = i - 1 {
    let start = rp[i]
    let diag = rp[i + 1] - 1
    let xi = z[i] / va[diag]
    z[i] = xi
    for p = start; p < diag; p = p + 1 {
      z[ci[p]] = z[ci[p]] - va[p] * xi
    }
  }
  if !is_finite_vector(z) {
    raise @err.SparseError::UnsupportedMatrix(
      "Ic0Precond::apply: non-finite result",
    )
  }
  z
}

///|
/// Dual-threshold incomplete LU preconditioner `ILUT(p, tau)`.
///
/// `L` stores strictly lower entries in CSR format (implicit unit diagonal).
/// `U` stores the diagonal `U[i, i]` first in each row, followed by strictly
/// upper entries in ascending column order.
#derive(Debug)
pub struct IlutPrecond {
  n : Int32
  l_row_ptr : Array[Int32]
  l_col_idx : Array[Int32]
  l_vals : Array[Double]
  u_row_ptr : Array[Int32]
  u_col_idx : Array[Int32]
  u_vals : Array[Double]
}

///|
fn min_heap_push(heap : Array[Int32], value : Int32) -> Unit {
  let mut idx = heap.length()
  heap.push(value)
  while idx > 0 {
    let parent = (idx - 1) / 2
    if heap[parent] <= heap[idx] {
      break
    }
    let tmp = heap[parent]
    heap[parent] = heap[idx]
    heap[idx] = tmp
    idx = parent
  }
}

///|
fn min_heap_pop(heap : Array[Int32]) -> Int32 {
  let top = heap[0]
  let last = heap.unsafe_pop()
  let len = heap.length()
  if len > 0 {
    heap[0] = last
    let mut idx = 0
    while true {
      let left = 2 * idx + 1
      let right = left + 1
      let mut smallest = idx
      if left < len && heap[left] < heap[smallest] {
        smallest = left
      }
      if right < len && heap[right] < heap[smallest] {
        smallest = right
      }
      if smallest == idx {
        break
      }
      let tmp = heap[idx]
      heap[idx] = heap[smallest]
      heap[smallest] = tmp
      idx = smallest
    }
  }
  top
}

///|
/// Filter candidates by magnitude threshold, retain at most `fill` largest
/// entries, and return their column indices sorted ascending.
fn select_kept_cols(
  cands : Array[Int32],
  w : Array[Double],
  tau : Double,
  fill : Int32,
) -> Array[Int32] {
  if fill == 0 {
    return []
  }
  let survivors : Array[Int32] = []
  for c in cands {
    let abs_v = Double::abs(w[c])
    if abs_v >= tau && abs_v > 0.0 {
      survivors.push(c)
    }
  }
  if survivors.length() > fill {
    survivors.sort_by((a, b) => Double::abs(w[b]).compare(Double::abs(w[a])))
    survivors.truncate(fill)
  }
  survivors.sort()
  survivors
}

///|
/// Compute the Saad `ILUT(fill, drop_tol)` factorization of a square matrix.
///
/// Defaults (`fill = 10`, `drop_tol = 1.0e-4`) balance memory usage and
/// iteration reduction on typical sparse PDE and advection-diffusion matrices.
pub fn IlutPrecond::new(
  a : @csr.Csr[Double],
  fill~ : Int32 = 10,
  drop_tol~ : Double = 1.0e-4,
) -> IlutPrecond raise @err.SparseError {
  if a.nrows() != a.ncols() {
    raise @err.SparseError::NotSquare(a.nrows(), a.ncols())
  }
  if fill < 0 {
    raise @err.SparseError::DimensionMismatch(
      "IlutPrecond::new: fill must be non-negative, got " + fill.to_string(),
    )
  }
  if !(drop_tol >= 0.0) || !is_finite_val(drop_tol) {
    raise @err.SparseError::DimensionMismatch(
      "IlutPrecond::new: drop_tol must be non-negative and finite, got " +
      drop_tol.to_string(),
    )
  }
  if !is_finite_vector(a.vals()) {
    raise @err.SparseError::UnsupportedMatrix(
      "IlutPrecond::new: matrix contains non-finite value",
    )
  }
  let n = a.nrows()
  @err.check_sparse_shape(n, n)
  if n == 0 {
    return {
      n: 0,
      l_row_ptr: [0],
      l_col_idx: [],
      l_vals: [],
      u_row_ptr: [0],
      u_col_idx: [],
      u_vals: [],
    }
  }
  let arp = a.row_ptr()
  let aci = a.col_idx()
  let ava = a.vals()
  let l_row_ptr : Array[Int32] = Array::make(n + 1, 0)
  let l_col_idx : Array[Int32] = []
  let l_vals : Array[Double] = []
  let u_row_ptr : Array[Int32] = Array::make(n + 1, 0)
  let u_col_idx : Array[Int32] = []
  let u_vals : Array[Double] = []
  let w : Array[Double] = Array::make(n, 0.0)
  let mark : Array[Int32] = Array::make(n, -1)
  let heap : Array[Int32] = []
  let l_cand : Array[Int32] = []
  let u_cand : Array[Int32] = []
  for i = 0; i < n; i = i + 1 {
    heap.clear()
    l_cand.clear()
    u_cand.clear()
    // Compute 2-norm of row i for relative dropping threshold.
    let row_slice : Array[Double] = Array(capacity=arp[i + 1] - arp[i])
    for p = arp[i]; p < arp[i + 1]; p = p + 1 {
      row_slice.push(ava[p])
    }
    let row_norm = norm2(row_slice)
    if row_norm == 0.0 {
      raise @err.SparseError::SingularPivot(i, 0.0)
    }
    let tau = drop_tol * row_norm
    mark[i] = i
    w[i] = 0.0
    // Scatter row i of A.
    for p = arp[i]; p < arp[i + 1]; p = p + 1 {
      let c = aci[p]
      let v = ava[p]
      if c == i {
        w[i] = v
      } else {
        mark[c] = i
        w[c] = v
        if c < i {
          min_heap_push(heap, c)
        } else {
          u_cand.push(c)
        }
      }
    }
    // Eliminate lower columns k < i in ascending order.
    while heap.length() > 0 {
      let k = min_heap_pop(heap)
      let wk = w[k]
      if wk == 0.0 {
        continue
      }
      let uk_start = u_row_ptr[k]
      let uk_end = u_row_ptr[k + 1]
      let u_kk = u_vals[uk_start]
      let lik = wk / u_kk
      if !is_finite_val(lik) {
        raise @err.SparseError::UnsupportedMatrix(
          "IlutPrecond::new: non-finite multiplier at row " + i.to_string(),
        )
      }
      // Drop threshold is relative to the unnormalized row scale (`wk` has
      // the same units as `tau = drop_tol * ||row_i||`); comparing the
      // dimensionless multiplier `lik` to `tau` breaks scale invariance on
      // large-magnitude matrices.
      if Double::abs(wk) < tau {
        w[k] = 0.0
        continue
      }
      w[k] = lik
      l_cand.push(k)
      for p = uk_start + 1; p < uk_end; p = p + 1 {
        let col = u_col_idx[p]
        let delta = -lik * u_vals[p]
        if mark[col] != i {
          mark[col] = i
          w[col] = delta
          if col < i {
            min_heap_push(heap, col)
          } else if col > i {
            u_cand.push(col)
          }
        } else {
          w[col] = w[col] + delta
        }
      }
    }
    // Select kept entries for L row i.
    // L multipliers have already been filtered above against the row-scaled
    // threshold while still in unnormalized units; w[c] now stores the
    // dimensionless multiplier, so do not re-apply `tau` (which carries the
    // matrix magnitude) here.
    let l_keep = select_kept_cols(l_cand, w, 0.0, fill)
    for c in l_keep {
      l_col_idx.push(c)
      l_vals.push(w[c])
    }
    l_row_ptr[i + 1] = l_col_idx.length()
    for c in l_cand {
      w[c] = 0.0
    }
    // Diagonal of U is always retained.
    let diag = w[i]
    w[i] = 0.0
    if diag == 0.0 || !is_finite_val(diag) {
      for c in u_cand {
        w[c] = 0.0
      }
      raise @err.SparseError::SingularPivot(i, diag)
    }
    u_col_idx.push(i)
    u_vals.push(diag)
    let u_keep = select_kept_cols(u_cand, w, tau, fill)
    for c in u_keep {
      u_col_idx.push(c)
      u_vals.push(w[c])
    }
    u_row_ptr[i + 1] = u_col_idx.length()
    for c in u_cand {
      w[c] = 0.0
    }
    let _ = @err.check_sparse_nnz(
      l_vals.length().to_int64() + u_vals.length().to_int64(),
    )
  }
  if !is_finite_vector(l_vals) || !is_finite_vector(u_vals) {
    raise @err.SparseError::UnsupportedMatrix(
      "IlutPrecond::new: factorization overflowed floating-point range",
    )
  }
  { n, l_row_ptr, l_col_idx, l_vals, u_row_ptr, u_col_idx, u_vals, }
}

///|
/// Total number of stored entries across `L` (strictly lower) and `U`
/// (including diagonal).
pub fn IlutPrecond::nnz(self : IlutPrecond) -> Int32 {
  self.l_vals.length() + self.u_vals.length()
}

///|
/// Apply `z = (L U)^-1 r` via forward and backward triangular solves.
pub fn IlutPrecond::apply(
  self : IlutPrecond,
  r : Array[Double],
) -> Array[Double] raise @err.SparseError {
  let n = self.n
  if r.length() != n {
    raise @err.SparseError::DimensionMismatch(
      "IlutPrecond::apply: r has length " +
      r.length().to_string() +
      ", expected " +
      n.to_string(),
    )
  }
  if !is_finite_vector(r) {
    raise @err.SparseError::UnsupportedMatrix(
      "IlutPrecond::apply: right-hand side contains non-finite value",
    )
  }
  if n == 0 {
    return []
  }
  let lrp = self.l_row_ptr
  let lci = self.l_col_idx
  let lva = self.l_vals
  let urp = self.u_row_ptr
  let uci = self.u_col_idx
  let uva = self.u_vals
  // Forward solve L y = r (unit lower triangular).
  let y : Array[Double] = Array::make(n, 0.0)
  for i = 0; i < n; i = i + 1 {
    let mut acc = r[i]
    for p = lrp[i]; p < lrp[i + 1]; p = p + 1 {
      acc = acc - lva[p] * y[lci[p]]
    }
    y[i] = acc
  }
  // Backward solve U z = y (diagonal U[i, i] stored first in row i).
  let z : Array[Double] = Array::make(n, 0.0)
  for i = n - 1; i >= 0; i = i - 1 {
    let start = urp[i]
    let end = urp[i + 1]
    let mut acc = y[i]
    for p = start + 1; p < end; p = p + 1 {
      acc = acc - uva[p] * z[uci[p]]
    }
    let diag = uva[start]
    if diag == 0.0 {
      raise @err.SparseError::SingularPivot(i, diag)
    }
    z[i] = acc / diag
  }
  if !is_finite_vector(z) {
    raise @err.SparseError::UnsupportedMatrix(
      "IlutPrecond::apply: non-finite result",
    )
  }
  z
}
