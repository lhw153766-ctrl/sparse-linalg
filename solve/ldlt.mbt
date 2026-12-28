// Sparse symmetric indefinite LDL^T factorization with diagonal pivoting.
//
// Factors a symmetric square matrix as
//   P A P^T = L D L^T
// where P is a permutation (optional AMD ordering refined by dynamic
// symmetric diagonal pivoting), L is unit lower triangular, and D is diagonal.
// Only the upper triangle of the input (with lower-triangle fallback for
// half-stored symmetric input) is read by the unchecked constructors.

///|
/// Sparse `L D L^T` factorization of a symmetric indefinite matrix.
///
/// `L` is stored by columns with the unit diagonal first in each column and
/// strictly lower entries sorted by row index. `D` stores the pivots in
/// elimination order; `perm[old_index] = new_index` encodes `P`.
#derive(Debug)
pub struct LdltFactor {
  n : Int32
  perm : Array[Int32]
  l_col_ptr : Array[Int32]
  l_row_idx : Array[Int32]
  l_vals : Array[Double]
  d_vals : Array[Double]
  inertia_pos : Int32
  inertia_neg : Int32
  inertia_zero : Int32
  det_sign : Int32
  log_abs_det : Double
}

///|
/// Matrix dimension `n`.
pub fn LdltFactor::n(self : LdltFactor) -> Int32 {
  self.n
}

///|
/// Number of stored entries across `L` (including its unit diagonal) and `D`.
pub fn LdltFactor::nnz(self : LdltFactor) -> Int32 {
  self.l_vals.length() + self.d_vals.length()
}

///|
/// Sylvester inertia `(positive, negative, zero)` of the pivots in `D`.
///
/// The returned triple is the number of positive, negative, and zero pivots.
/// Zero pivots are rejected during factorization by `SingularPivot`, so the
/// third component is zero for every successfully constructed factor.
pub fn LdltFactor::inertia(self : LdltFactor) -> (Int32, Int32, Int32) {
  (self.inertia_pos, self.inertia_neg, self.inertia_zero)
}

///|
/// Returns `(log(|det(P A P^T)|), sign(det(P A P^T)))`; since
/// `det(P A P^T) = det(A)`, this is `(log(|det(A)|), sign(det(A)))`.
/// For an empty 0x0 matrix returns `(0.0, 1)`.
pub fn LdltFactor::log_abs_determinant(self : LdltFactor) -> (Double, Int32) {
  (self.log_abs_det, self.det_sign)
}

///|
/// Build a sparse symmetric `L D L^T` factorization.
///
/// The matrix must be square and have finite entries. The upper triangle is
/// used (with lower-triangle fallback when a pair is stored only below the
/// diagonal); symmetry is not verified. A zero (or numerically zero) pivot,
/// i.e. when no active diagonal entry is nonzero, raises `SingularPivot`;
/// non-finite values, non-square shapes, and unsupported dimensions raise
/// `SparseError`.
pub fn LdltFactor::new(
  a : @csr.Csr[Double],
) -> LdltFactor raise @err.SparseError {
  ldlt_factor_core(a, false, false)
}

///|
/// Build a sparse symmetric `L D L^T` factorization after verifying that the
/// stored matrix is exactly symmetric (`Csr::is_symmetric`).
///
/// Raises `UnsupportedMatrix` when the matrix is not symmetric, in addition
/// to the validation performed by `LdltFactor::new`.
pub fn LdltFactor::new_checked(
  a : @csr.Csr[Double],
) -> LdltFactor raise @err.SparseError {
  ldlt_factor_core(a, true, false)
}

///|
/// Build a sparse symmetric `L D L^T` factorization using an AMD
/// fill-reducing ordering as the pivot preference order.
///
/// Dynamic symmetric diagonal pivoting still selects a different active
/// variable when the preferred diagonal would be zero or negligibly small,
/// preserving numerical robustness on indefinite and saddle-point systems.
pub fn LdltFactor::new_with_amd(
  a : @csr.Csr[Double],
) -> LdltFactor raise @err.SparseError {
  ldlt_factor_core(a, false, true)
}

///|
/// Shared implementation of the sparse symmetric indefinite LDL^T
/// factorization.
fn ldlt_factor_core(
  a : @csr.Csr[Double],
  check_symmetry : Bool,
  use_amd : Bool,
) -> LdltFactor raise @err.SparseError {
  if a.nrows() != a.ncols() {
    raise @err.SparseError::NotSquare(a.nrows(), a.ncols())
  }
  let n = a.nrows()
  @err.check_sparse_shape(n, n)
  if !is_finite_vector(a.vals()) {
    raise @err.SparseError::UnsupportedMatrix(
      "LdltFactor::new: matrix contains non-finite entry",
    )
  }
  if check_symmetry && !a.is_symmetric() {
    raise @err.SparseError::UnsupportedMatrix(
      "LdltFactor::new_checked: matrix must be symmetric",
    )
  }
  if n == 0 {
    return {
      n: 0,
      perm: [],
      l_col_ptr: [0],
      l_row_idx: [],
      l_vals: [],
      d_vals: [],
      inertia_pos: 0,
      inertia_neg: 0,
      inertia_zero: 0,
      det_sign: 1,
      log_abs_det: 0.0,
    }
  }
  @err.check_workspace_capacity(4L * n.to_int64() + a.nnz().to_int64() + 16L)
  // Preference order: natural or AMD fill-reducing order.
  let init_order : Array[Int32] = Array::make(n, 0)
  if use_amd {
    let perm_a = @reorder.approximate_minimum_degree(a)
    for i = 0; i < n; i = i + 1 {
      init_order[perm_a[i]] = i
    }
  } else {
    for i = 0; i < n; i = i + 1 {
      init_order[i] = i
    }
  }
  let arp = a.row_ptr()
  let aci = a.col_idx()
  let ava = a.vals()
  let diag : Array[Double] = Array::make(n, 0.0)
  let rows : Array[Map[Int32, Double]] = Array::makei(n, _ => {})
  // Read the symmetric matrix: upper entries take precedence, with
  // lower-triangle fallback for half-stored input.
  for i = 0; i < n; i = i + 1 {
    for k = arp[i]; k < arp[i + 1]; k = k + 1 {
      let j = aci[k]
      let v = ava[k]
      if j == i {
        diag[i] = v
      } else if v != 0.0 {
        if j > i {
          rows[i].set(j, v)
          rows[j].set(i, v)
        } else if !rows[j].contains(i) {
          rows[i].set(j, v)
          rows[j].set(i, v)
        }
      }
    }
  }
  let active : Array[Bool] = Array::make(n, true)
  let perm : Array[Int32] = Array::make(n, 0)
  let d_vals : Array[Double] = Array::make(n, 0.0)
  let l_cols_rows : Array[Array[Int32]] = Array::makei(n, _ => [])
  let l_cols_vals : Array[Array[Double]] = Array::makei(n, _ => [])
  let mut pref_ptr = 0
  let mut pos_count = 0
  let mut neg_count = 0
  let mut zero_count = 0
  let mut det_sign = 1
  let mut log_abs_det = 0.0
  let mut total_l = 0L
  let mut work = 0L
  for step = 0; step < n; step = step + 1 {
    while pref_ptr < n && !active[init_order[pref_ptr]] {
      pref_ptr = pref_ptr + 1
    }
    let mut max_abs = 0.0
    let mut argmax = -1
    for i = 0; i < n; i = i + 1 {
      if active[i] {
        let a_ii = Double::abs(diag[i])
        if a_ii > max_abs {
          max_abs = a_ii
          argmax = i
        }
      }
    }
    if argmax < 0 || max_abs == 0.0 {
      raise @err.SparseError::SingularPivot(step, 0.0)
    }
    if !is_finite_val(max_abs) {
      raise @err.SparseError::UnsupportedMatrix(
        "LdltFactor::new: non-finite diagonal entry at pivot step " +
        step.to_string(),
      )
    }
    let mut pivot = argmax
    if pref_ptr < n {
      let pref = init_order[pref_ptr]
      if active[pref] {
        let pa = Double::abs(diag[pref])
        if pa > 0.0 && pa >= 1.0e-8 * max_abs {
          pivot = pref
        }
      }
    }
    let d = diag[pivot]
    if !is_finite_val(d) {
      raise @err.SparseError::UnsupportedMatrix(
        "LdltFactor::new: non-finite pivot at step " + step.to_string(),
      )
    }
    if d == 0.0 {
      raise @err.SparseError::SingularPivot(step, d)
    }
    active[pivot] = false
    perm[pivot] = step
    d_vals[step] = d
    if d > 0.0 {
      pos_count = pos_count + 1
      log_abs_det = log_abs_det + @math.ln(d)
    } else {
      neg_count = neg_count + 1
      det_sign = -det_sign
      log_abs_det = log_abs_det + @math.ln(-d)
    }
    if d == 0.0 {
      zero_count = zero_count + 1
    }
    // Collect active neighbours of the pivot from the dynamic Schur matrix.
    let nbr_idx : Array[Int32] = []
    let nbr_val : Array[Double] = []
    for key in rows[pivot].keys() {
      if active[key] {
        match rows[pivot].get(key) {
          Some(v) =>
            if v != 0.0 {
              nbr_idx.push(key)
              nbr_val.push(v)
            }
          None => ()
        }
      }
    }
    let m = nbr_idx.length()
    let l_full : Array[Double] = Array::make(m, 0.0)
    let l_rows : Array[Int32] = []
    let l_vals_col : Array[Double] = []
    for t = 0; t < m; t = t + 1 {
      let li = nbr_val[t] / d
      if !is_finite_val(li) {
        raise @err.SparseError::UnsupportedMatrix(
          "LdltFactor::new: multiplier overflowed at pivot step " +
          step.to_string(),
        )
      }
      l_full[t] = li
      if li != 0.0 {
        l_rows.push(nbr_idx[t])
        l_vals_col.push(li)
      }
    }
    l_cols_rows[step] = l_rows
    l_cols_vals[step] = l_vals_col
    total_l = total_l + l_rows.length().to_int64()
    let _ = @err.check_sparse_nnz(total_l + n.to_int64())
    // Rank-1 Schur complement update on the neighbour clique.
    for a_idx = 0; a_idx < m; a_idx = a_idx + 1 {
      let i = nbr_idx[a_idx]
      let vi = nbr_val[a_idx]
      let li = l_full[a_idx]
      let new_diag = diag[i] - li * vi
      if !is_finite_val(new_diag) {
        raise @err.SparseError::UnsupportedMatrix(
          "LdltFactor::new: Schur complement overflowed at pivot step " +
          step.to_string(),
        )
      }
      diag[i] = new_diag
      for b_idx = a_idx + 1; b_idx < m; b_idx = b_idx + 1 {
        let j = nbr_idx[b_idx]
        let vj = nbr_val[b_idx]
        let delta = li * vj
        let old = match rows[i].get(j) {
          Some(v) => v
          None => 0.0
        }
        let nv = old - delta
        if !is_finite_val(nv) {
          raise @err.SparseError::UnsupportedMatrix(
            "LdltFactor::new: Schur complement overflowed at pivot step " +
            step.to_string(),
          )
        }
        work = work + 2L
        let _ = @err.check_sparse_nnz(work)
        if nv != 0.0 {
          rows[i].set(j, nv)
          rows[j].set(i, nv)
        } else {
          rows[i].remove(j)
          rows[j].remove(i)
        }
      }
    }
    for i in nbr_idx {
      rows[i].remove(pivot)
    }
    rows[pivot] = {}
  }
  // Flatten L into column-oriented storage, remapping original row indices
  // through the pivoting permutation and sorting each column.
  let factor_l_len = @err.check_sparse_nnz(total_l + n.to_int64())
  @err.check_workspace_capacity(
    2L * factor_l_len.to_int64() + 5L * n.to_int64() + 16L,
  )
  let l_col_ptr : Array[Int32] = Array::make(n + 1, 0)
  let l_row_idx : Array[Int32] = Array::make(factor_l_len, 0)
  let l_vals : Array[Double] = Array::make(factor_l_len, 0.0)
  let mut out_pos = 0
  for step = 0; step < n; step = step + 1 {
    l_row_idx[out_pos] = step
    l_vals[out_pos] = 1.0
    out_pos = out_pos + 1
    let lr = l_cols_rows[step]
    let lv = l_cols_vals[step]
    let len = lr.length()
    if len > 1 {
      let ord : Array[Int32] = Array::makei(len, k => k)
      ord.sort_by((x, y) => perm[lr[x]].compare(perm[lr[y]]))
      for idx in ord {
        l_row_idx[out_pos] = perm[lr[idx]]
        l_vals[out_pos] = lv[idx]
        out_pos = out_pos + 1
      }
    } else if len == 1 {
      l_row_idx[out_pos] = perm[lr[0]]
      l_vals[out_pos] = lv[0]
      out_pos = out_pos + 1
    }
    l_col_ptr[step + 1] = out_pos
  }
  {
    n,
    perm,
    l_col_ptr,
    l_row_idx,
    l_vals,
    d_vals,
    inertia_pos: pos_count,
    inertia_neg: neg_count,
    inertia_zero: zero_count,
    det_sign,
    log_abs_det,
  }
}

///|
/// Solve `A x = b` using the `L D L^T` factorization.
///
/// Raises `DimensionMismatch` if `b` does not have length `n` and
/// `UnsupportedMatrix` if `b` or the computed solution contains non-finite
/// values.
pub fn LdltFactor::solve(
  self : LdltFactor,
  b : Array[Double],
) -> Array[Double] raise @err.SparseError {
  let n = self.n
  if b.length() != n {
    raise @err.SparseError::DimensionMismatch(
      "LdltFactor::solve: b has length " +
      b.length().to_string() +
      ", expected " +
      n.to_string(),
    )
  }
  if !is_finite_vector(b) {
    raise @err.SparseError::UnsupportedMatrix(
      "LdltFactor::solve: right-hand side contains non-finite value",
    )
  }
  if n == 0 {
    return []
  }
  let y = @reorder.permute_vec(b, self.perm)
  let lcp = self.l_col_ptr
  let lri = self.l_row_idx
  let lva = self.l_vals
  // Forward solve L y = P b (unit lower triangular).
  for k = 0; k < n; k = k + 1 {
    let yk = y[k]
    if yk == 0.0 {
      continue
    }
    for p = lcp[k] + 1; p < lcp[k + 1]; p = p + 1 {
      y[lri[p]] = y[lri[p]] - lva[p] * yk
    }
  }
  // Apply diagonal D.
  let dv = self.d_vals
  for k = 0; k < n; k = k + 1 {
    let dk = dv[k]
    if dk == 0.0 {
      raise @err.SparseError::SingularPivot(k, dk)
    }
    y[k] = y[k] / dk
  }
  // Backward solve L^T x = D^-1 y.
  for k = n - 1; k >= 0; k = k - 1 {
    let mut acc = y[k]
    for p = lcp[k] + 1; p < lcp[k + 1]; p = p + 1 {
      acc = acc - lva[p] * y[lri[p]]
    }
    y[k] = acc
  }
  let out = @reorder.unpermute_vec(y, self.perm)
  if !is_finite_vector(out) {
    raise @err.SparseError::UnsupportedMatrix(
      "LdltFactor::solve: solution overflowed floating-point range",
    )
  }
  out
}

///|
/// Solve multiple right-hand sides `A x_j = b_j` reusing the same LDL^T
/// factorization.
pub fn LdltFactor::solve_multi(
  self : LdltFactor,
  bs : Array[Array[Double]],
) -> Array[Array[Double]] raise @err.SparseError {
  let out : Array[Array[Double]] = Array(capacity=bs.length())
  for b in bs {
    out.push(self.solve(b))
  }
  out
}
