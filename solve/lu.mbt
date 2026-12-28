// Left-looking Gilbert-Peierls sparse LU factorization with partial pivoting.
//
// Follows Davis, "Direct Methods for Sparse Linear Systems", Ch. 6:
//   P * (Q * A * Q^T) = L * U
// where:
//   - Q is an optional symmetric fill-reducing ordering (AMD in `new_with_amd`),
//   - P is the row permutation chosen dynamically by partial pivoting
//     (`row_perm[k]` is the row of B = Q A Q^T pivoted at step `k`),
//   - L is unit lower triangular stored by columns (unit diagonal 1.0 first in
//     each column, followed by strictly lower entries),
//   - U is upper triangular stored by columns (strictly upper entries followed by
//     the diagonal `U[k, k]` at the last slot of each column).

///|
/// Sparse LU factorization `P B = L U`, with optional symmetric AMD ordering
/// `B = Q A Q^T`.
#derive(Debug)
pub struct LuFactor {
  n : Int32
  // Optional symmetric AMD ordering (`perm[old] = new`).
  col_perm : Array[Int32]?
  // Row permutation from partial pivoting: `row_perm[k]` is pivoted at step k.
  row_perm : Array[Int32]
  // Column-oriented L (index 0 of each column is unit diagonal 1.0).
  l_col_ptr : Array[Int32]
  l_row_idx : Array[Int32]
  l_vals : Array[Double]
  // Column-oriented U (last entry of each column is diagonal U[k, k]).
  u_col_ptr : Array[Int32]
  u_row_idx : Array[Int32]
  u_vals : Array[Double]
  // Sign of det(A) (+1 or -1) and log(|det(A)|).
  det_sign : Int32
  log_abs_det : Double
}

///|
/// Matrix dimension `n`.
pub fn LuFactor::n(self : LuFactor) -> Int32 {
  self.n
}

///|
/// Number of stored entries in `L` (including the unit diagonal).
pub fn LuFactor::l_nnz(self : LuFactor) -> Int32 {
  self.l_vals.length()
}

///|
/// Number of stored entries in `U` (including the diagonal).
pub fn LuFactor::u_nnz(self : LuFactor) -> Int32 {
  self.u_vals.length()
}

///|
/// Total number of stored entries across `L` and `U`.
pub fn LuFactor::nnz(self : LuFactor) -> Int32 {
  self.l_vals.length() + self.u_vals.length()
}

///|
/// Returns `(log(|det(A)|), sign(det(A)))`, where `sign` is `+1` or `-1`.
/// For an empty 0x0 matrix, returns `(0.0, 1)`.
pub fn LuFactor::log_abs_determinant(self : LuFactor) -> (Double, Int32) {
  (self.log_abs_det, self.det_sign)
}

///|
/// Compute the parity (+1 even, -1 odd) of a permutation via cycle traversal.
fn permutation_sign(perm : Array[Int32]) -> Int32 {
  let n = perm.length()
  let visited : Array[Bool] = Array::make(n, false)
  let mut sign = 1
  for i = 0; i < n; i = i + 1 {
    if !visited[i] {
      let mut len = 0
      let mut cur = i
      while !visited[cur] {
        visited[cur] = true
        cur = perm[cur]
        len = len + 1
      }
      if len % 2 == 0 {
        sign = -sign
      }
    }
  }
  sign
}

///|
/// Iterative postorder DFS in `L` starting from `start_row`.
///
/// Pivoted rows (`pinv[r] >= 0`) are appended to `xi` in postorder so that
/// reading `xi` backwards yields topological order for `L x = b`. Unpivoted
/// rows (`pinv[r] < 0`) are collected in `unpivoted`.
fn lu_dfs(
  start_row : Int32,
  step : Int32,
  pinv : Array[Int32],
  mark : Array[Int32],
  l_rows : Array[Array[Int32]],
  xi : Array[Int32],
  unpivoted : Array[Int32],
  stack_node : Array[Int32],
  stack_pos : Array[Int32],
) -> Unit {
  if mark[start_row] == step {
    return
  }
  if pinv[start_row] < 0 {
    mark[start_row] = step
    unpivoted.push(start_row)
    return
  }
  stack_node.clear()
  stack_pos.clear()
  mark[start_row] = step
  stack_node.push(start_row)
  // Start at index 1 to skip the unit diagonal stored at index 0.
  stack_pos.push(1)
  while stack_node.length() > 0 {
    let top = stack_node.length() - 1
    let r = stack_node[top]
    let j = pinv[r]
    let pos = stack_pos[top]
    let col = l_rows[j]
    if pos < col.length() {
      stack_pos[top] = pos + 1
      let next_r = col[pos]
      if mark[next_r] != step {
        mark[next_r] = step
        if pinv[next_r] < 0 {
          unpivoted.push(next_r)
        } else {
          stack_node.push(next_r)
          stack_pos.push(1)
        }
      }
    } else {
      let _ = stack_node.pop()
      let _ = stack_pos.pop()
      xi.push(r)
    }
  }
}

///|
/// Internal core factorization on an already-ordered square matrix `b`.
fn lu_factor_core(
  b : @csr.Csr[Double],
  pivot_tol : Double,
  col_perm : Array[Int32]?,
) -> LuFactor raise @err.SparseError {
  if b.nrows() != b.ncols() {
    raise @err.SparseError::NotSquare(b.nrows(), b.ncols())
  }
  if !(pivot_tol > 0.0 && pivot_tol <= 1.0) || !is_finite_val(pivot_tol) {
    raise @err.SparseError::DimensionMismatch(
      "LuFactor::new: pivot_tol must be in (0.0, 1.0], got " +
      pivot_tol.to_string(),
    )
  }
  let n = b.nrows()
  @err.check_sparse_shape(n, n)
  let va = b.vals()
  if !is_finite_vector(va) {
    raise @err.SparseError::UnsupportedMatrix(
      "LuFactor::new: matrix contains non-finite entry",
    )
  }
  if n == 0 {
    return {
      n: 0,
      col_perm,
      row_perm: [],
      l_col_ptr: [0],
      l_row_idx: [],
      l_vals: [],
      u_col_ptr: [0],
      u_row_idx: [],
      u_vals: [],
      det_sign: 1,
      log_abs_det: 0.0,
    }
  }
  let csc = @csc.Csc::from_csr(b)
  let cp = csc.col_ptr()
  let ri = csc.row_idx()
  let av = csc.vals()
  let pinv : Array[Int32] = Array::make(n, -1)
  let row_perm : Array[Int32] = Array::make(n, 0)
  let mark : Array[Int32] = Array::make(n, -1)
  let x : Array[Double] = Array::make(n, 0.0)
  // Per-column dynamic buffers during factorization (flattened at the end).
  let l_rows_dyn : Array[Array[Int32]] = Array::makei(n, _ => [])
  let l_vals_dyn : Array[Array[Double]] = Array::makei(n, _ => [])
  let u_rows_dyn : Array[Array[Int32]] = Array::makei(n, _ => [])
  let u_vals_dyn : Array[Array[Double]] = Array::makei(n, _ => [])
  let xi : Array[Int32] = []
  let unpivoted : Array[Int32] = []
  let stack_node : Array[Int32] = []
  let stack_pos : Array[Int32] = []
  let mut total_l = 0L
  let mut total_u = 0L
  let mut log_abs_det = 0.0
  let mut sign = 1
  for k = 0; k < n; k = k + 1 {
    xi.clear()
    unpivoted.clear()
    // 1. Symbolic reach + scatter column k of B.
    for p = cp[k]; p < cp[k + 1]; p = p + 1 {
      let r = ri[p]
      lu_dfs(r, k, pinv, mark, l_rows_dyn, xi, unpivoted, stack_node, stack_pos)
      x[r] = av[p]
    }
    // 2. Sparse lower-triangular solve over pivoted reachable nodes in
    // topological order (reverse of postorder in `xi`).
    let u_r : Array[Int32] = Array(capacity=xi.length() + 1)
    let u_v : Array[Double] = Array(capacity=xi.length() + 1)
    for t = xi.length() - 1; t >= 0; t = t - 1 {
      let r = xi[t]
      let j = pinv[r]
      let xj = x[r]
      x[r] = 0.0
      if xj == 0.0 {
        continue
      }
      if !is_finite_val(xj) {
        raise @err.SparseError::UnsupportedMatrix(
          "LuFactor::new: factorization overflowed at column " + k.to_string(),
        )
      }
      u_r.push(j)
      u_v.push(xj)
      let l_col_r = l_rows_dyn[j]
      let l_col_v = l_vals_dyn[j]
      for m = 1; m < l_col_r.length(); m = m + 1 {
        let target = l_col_r[m]
        x[target] = x[target] - l_col_v[m] * xj
      }
    }
    // 3. Partial pivoting among unpivoted candidates.
    let mut piv_row = -1
    let mut max_abs = 0.0
    for r in unpivoted {
      let v = x[r]
      if !is_finite_val(v) {
        raise @err.SparseError::UnsupportedMatrix(
          "LuFactor::new: non-finite entry encountered at column " +
          k.to_string(),
        )
      }
      let abs_v = Double::abs(v)
      if abs_v > max_abs {
        max_abs = abs_v
        piv_row = r
      }
    }
    if piv_row < 0 || max_abs == 0.0 {
      // Clear workspace before raising (defensive hygiene).
      for r in unpivoted {
        x[r] = 0.0
      }
      raise @err.SparseError::SingularPivot(k, 0.0)
    }
    // Diagonal preference when threshold allows (reduces fill-in).
    if pinv[k] < 0 && mark[k] == k {
      let diag_abs = Double::abs(x[k])
      if diag_abs > 0.0 && diag_abs >= pivot_tol * max_abs {
        piv_row = k
      }
    }
    let piv = x[piv_row]
    pinv[piv_row] = k
    row_perm[k] = piv_row
    log_abs_det = log_abs_det + @math.ln(Double::abs(piv))
    if piv < 0.0 {
      sign = -sign
    }
    // Store U[k, k] at the last position of column k.
    u_r.push(k)
    u_v.push(piv)
    u_rows_dyn[k] = u_r
    u_vals_dyn[k] = u_v
    total_u = total_u + u_r.length().to_int64()
    let _ = @err.check_sparse_nnz(total_u)
    // Store L[:, k] with unit diagonal at index 0.
    let l_r : Array[Int32] = [piv_row]
    let l_v : Array[Double] = [1.0]
    x[piv_row] = 0.0
    for r in unpivoted {
      if r == piv_row {
        continue
      }
      let v = x[r]
      x[r] = 0.0
      if v != 0.0 {
        let multiplier = v / piv
        if !is_finite_val(multiplier) {
          raise @err.SparseError::UnsupportedMatrix(
            "LuFactor::new: multiplier overflowed at column " + k.to_string(),
          )
        }
        l_r.push(r)
        l_v.push(multiplier)
      }
    }
    l_rows_dyn[k] = l_r
    l_vals_dyn[k] = l_v
    total_l = total_l + l_r.length().to_int64()
    let _ = @err.check_sparse_nnz(total_l)
  }
  sign = sign * permutation_sign(row_perm)
  // Flatten L (remapping row indices through `pinv`) and U into flat CSC arrays.
  let l_nnz = @err.check_sparse_nnz(total_l)
  let u_nnz = @err.check_sparse_nnz(total_u)
  let l_col_ptr : Array[Int32] = Array::make(n + 1, 0)
  let l_row_idx : Array[Int32] = Array::make(l_nnz, 0)
  let l_vals : Array[Double] = Array::make(l_nnz, 0.0)
  let u_col_ptr : Array[Int32] = Array::make(n + 1, 0)
  let u_row_idx : Array[Int32] = Array::make(u_nnz, 0)
  let u_vals : Array[Double] = Array::make(u_nnz, 0.0)
  let mut lp = 0
  let mut up = 0
  for k = 0; k < n; k = k + 1 {
    let lr = l_rows_dyn[k]
    let lv = l_vals_dyn[k]
    for m = 0; m < lr.length(); m = m + 1 {
      l_row_idx[lp] = pinv[lr[m]]
      l_vals[lp] = lv[m]
      lp = lp + 1
    }
    l_col_ptr[k + 1] = lp
    let ur = u_rows_dyn[k]
    let uv = u_vals_dyn[k]
    for m = 0; m < ur.length(); m = m + 1 {
      u_row_idx[up] = ur[m]
      u_vals[up] = uv[m]
      up = up + 1
    }
    u_col_ptr[k + 1] = up
  }
  {
    n,
    col_perm,
    row_perm,
    l_col_ptr,
    l_row_idx,
    l_vals,
    u_col_ptr,
    u_row_idx,
    u_vals,
    det_sign: sign,
    log_abs_det,
  }
}

///|
/// Factorize a general square sparse matrix with Gilbert-Peierls LU and
/// partial pivoting.
///
/// `pivot_tol` lies in `(0.0, 1.0]` (default `1.0` for standard partial
/// pivoting). Smaller values prefer the diagonal entry whenever its magnitude
/// is at least `pivot_tol * max_abs`, trading a modest stability margin for
/// lower fill-in.
pub fn LuFactor::new(
  a : @csr.Csr[Double],
  pivot_tol~ : Double = 1.0,
) -> LuFactor raise @err.SparseError {
  lu_factor_core(a, pivot_tol, None)
}

///|
/// Factorize a general square sparse matrix after applying symmetric AMD
/// fill-reducing ordering (`Q A Q^T`). The permutation is applied transparently
/// by `solve` and `solve_transpose`.
pub fn LuFactor::new_with_amd(
  a : @csr.Csr[Double],
  pivot_tol~ : Double = 1.0,
) -> LuFactor raise @err.SparseError {
  if a.nrows() != a.ncols() {
    raise @err.SparseError::NotSquare(a.nrows(), a.ncols())
  }
  if a.nrows() == 0 {
    return lu_factor_core(a, pivot_tol, None)
  }
  let (ordered, perm) = @reorder.reorder_amd(a)
  lu_factor_core(ordered, pivot_tol, Some(perm))
}

///|
/// Solve `A x = b` using the LU factorization.
pub fn LuFactor::solve(
  self : LuFactor,
  b : Array[Double],
) -> Array[Double] raise @err.SparseError {
  let n = self.n
  if b.length() != n {
    raise @err.SparseError::DimensionMismatch(
      "LuFactor::solve: b has length " +
      b.length().to_string() +
      ", expected " +
      n.to_string(),
    )
  }
  if !is_finite_vector(b) {
    raise @err.SparseError::UnsupportedMatrix(
      "LuFactor::solve: right-hand side contains non-finite value",
    )
  }
  if n == 0 {
    return []
  }
  // Apply optional AMD permutation Q, then pivoting permutation P.
  let b_ord = match self.col_perm {
    Some(p) => @reorder.permute_vec(b, p)
    None => b
  }
  let y : Array[Double] = Array::make(n, 0.0)
  for k = 0; k < n; k = k + 1 {
    y[k] = b_ord[self.row_perm[k]]
  }
  // Forward solve L y = P b_ord (column-oriented; diagonal is implicitly 1).
  let lcp = self.l_col_ptr
  let lri = self.l_row_idx
  let lva = self.l_vals
  for k = 0; k < n; k = k + 1 {
    let yk = y[k]
    if yk == 0.0 {
      continue
    }
    for p = lcp[k] + 1; p < lcp[k + 1]; p = p + 1 {
      y[lri[p]] = y[lri[p]] - lva[p] * yk
    }
  }
  // Backward solve U x = y (column-oriented; diagonal U[k, k] is last slot).
  let ucp = self.u_col_ptr
  let uri = self.u_row_idx
  let uva = self.u_vals
  for k = n - 1; k >= 0; k = k - 1 {
    let end = ucp[k + 1] - 1
    let diag = uva[end]
    if diag == 0.0 {
      raise @err.SparseError::SingularPivot(k, diag)
    }
    let xk = y[k] / diag
    y[k] = xk
    if xk == 0.0 {
      continue
    }
    for p = ucp[k]; p < end; p = p + 1 {
      y[uri[p]] = y[uri[p]] - uva[p] * xk
    }
  }
  let out = match self.col_perm {
    Some(p) => @reorder.unpermute_vec(y, p)
    None => y
  }
  if !is_finite_vector(out) {
    raise @err.SparseError::UnsupportedMatrix(
      "LuFactor::solve: solution overflowed floating-point range",
    )
  }
  out
}

///|
/// Solve the transposed system `A^T x = b` using the same LU factorization.
pub fn LuFactor::solve_transpose(
  self : LuFactor,
  b : Array[Double],
) -> Array[Double] raise @err.SparseError {
  let n = self.n
  if b.length() != n {
    raise @err.SparseError::DimensionMismatch(
      "LuFactor::solve_transpose: b has length " +
      b.length().to_string() +
      ", expected " +
      n.to_string(),
    )
  }
  if !is_finite_vector(b) {
    raise @err.SparseError::UnsupportedMatrix(
      "LuFactor::solve_transpose: right-hand side contains non-finite value",
    )
  }
  if n == 0 {
    return []
  }
  // Since P (Q A Q^T) = L U, (Q A^T Q^T) P^T = U^T L^T.
  let y = match self.col_perm {
    Some(p) => @reorder.permute_vec(b, p)
    None => b.copy()
  }
  // Forward solve U^T z = y (each column k of U is row k of U^T).
  let ucp = self.u_col_ptr
  let uri = self.u_row_idx
  let uva = self.u_vals
  for k = 0; k < n; k = k + 1 {
    let end = ucp[k + 1] - 1
    let mut acc = y[k]
    for p = ucp[k]; p < end; p = p + 1 {
      acc = acc - uva[p] * y[uri[p]]
    }
    let diag = uva[end]
    if diag == 0.0 {
      raise @err.SparseError::SingularPivot(k, diag)
    }
    y[k] = acc / diag
  }
  // Backward solve L^T w = z (each column k of L is row k of L^T).
  let lcp = self.l_col_ptr
  let lri = self.l_row_idx
  let lva = self.l_vals
  for k = n - 1; k >= 0; k = k - 1 {
    let mut acc = y[k]
    for p = lcp[k] + 1; p < lcp[k + 1]; p = p + 1 {
      acc = acc - lva[p] * y[lri[p]]
    }
    y[k] = acc
  }
  // Apply P^T: x_ord[row_perm[k]] = y[k].
  let tmp : Array[Double] = Array::make(n, 0.0)
  for k = 0; k < n; k = k + 1 {
    tmp[self.row_perm[k]] = y[k]
  }
  let out = match self.col_perm {
    Some(p) => @reorder.unpermute_vec(tmp, p)
    None => tmp
  }
  if !is_finite_vector(out) {
    raise @err.SparseError::UnsupportedMatrix(
      "LuFactor::solve_transpose: solution overflowed floating-point range",
    )
  }
  out
}

///|
/// Solve multiple right-hand sides `A x_j = b_j` reusing the same LU factor.
pub fn LuFactor::solve_multi(
  self : LuFactor,
  bs : Array[Array[Double]],
) -> Array[Array[Double]] raise @err.SparseError {
  let out : Array[Array[Double]] = Array(capacity=bs.length())
  for b in bs {
    out.push(self.solve(b))
  }
  out
}

///|
/// Refactorize an updated square matrix `a` while reusing the cached symmetric
/// fill-reducing ordering (`col_perm`, if any) from `self`.
///
/// Numeric Gilbert-Peierls partial pivoting is still performed so pivoting
/// remains stable across Newton or time-stepping updates where entry values
/// change sign or magnitude.
pub fn LuFactor::refactorize(
  self : LuFactor,
  a : @csr.Csr[Double],
  pivot_tol~ : Double = 1.0,
) -> LuFactor raise @err.SparseError {
  if a.nrows() != a.ncols() {
    raise @err.SparseError::NotSquare(a.nrows(), a.ncols())
  }
  if a.nrows() != self.n {
    raise @err.SparseError::DimensionMismatch(
      "LuFactor::refactorize: matrix dimension " +
      a.nrows().to_string() +
      " does not match factor dimension " +
      self.n.to_string(),
    )
  }
  match self.col_perm {
    None => lu_factor_core(a, pivot_tol, None)
    Some(p) => {
      let ordered = @reorder.permute(a, p)
      lu_factor_core(ordered, pivot_tol, Some(p.copy()))
    }
  }
}

///|
/// Factorize with AMD ordering and solve `A x = b` in a single call.
pub fn solve_lu(
  a : @csr.Csr[Double],
  b : Array[Double],
) -> Array[Double] raise @err.SparseError {
  LuFactor::new_with_amd(a).solve(b)
}

///|
/// Iteratively refine a solution of `A x = b` using the existing
/// `LuFactor` factorization.
///
/// Starting from `x = self.solve(b)`, each step forms the residual
/// `r = b - A x` with the compensated residual routine (per-row power-of-two
/// scaling, Dekker product splitting, and Neumaier accumulation), solves
/// `A dx = r` with the same factor, and forms `x_candidate = x + dx`. The
/// update is accepted only when the true compensated relative residual
/// `relative_residual(a, x_candidate, b)` is strictly smaller than the best
/// residual seen so far. At least one step is attempted whenever
/// `max_steps > 0` (even if the initial residual is already below `tol`),
/// so ill-conditioned systems can still gain accuracy; after an accepted
/// update, iteration stops early when the best relative residual reaches
/// `tol`, and it also stops when an update would not strictly improve the
/// residual.
///
/// Returns `(best_x, best_relative_residual)`. Raises
/// `DimensionMismatch` if `a` or `b` are incompatible with the factor,
/// `max_steps` is negative, or `tol` is not positive and finite, and
/// propagates errors from solving or residual evaluation.
pub fn LuFactor::solve_refined(
  self : LuFactor,
  a : @csr.Csr[Double],
  b : Array[Double],
  max_steps~ : Int32 = 3,
  tol~ : Double = 1.0e-14,
) -> (Array[Double], Double) raise @err.SparseError {
  check_system(a, b)
  if a.nrows() != self.n {
    raise @err.SparseError::DimensionMismatch(
      "LuFactor::solve_refined: matrix dimension " +
      a.nrows().to_string() +
      " does not match factor dimension " +
      self.n.to_string(),
    )
  }
  if max_steps < 0 {
    raise @err.SparseError::DimensionMismatch(
      "LuFactor::solve_refined: max_steps must be non-negative, got " +
      max_steps.to_string(),
    )
  }
  if !(tol > 0.0) || !is_finite_val(tol) {
    raise @err.SparseError::DimensionMismatch(
      "LuFactor::solve_refined: tol must be positive and finite, got " +
      tol.to_string(),
    )
  }
  if self.n == 0 {
    return ([], 0.0)
  }
  let mut x = self.solve(b)
  let mut best_res = relative_residual(a, x, b)
  if !is_finite_val(best_res) {
    raise @err.SparseError::UnsupportedMatrix(
      "LuFactor::solve_refined: initial relative residual is non-finite",
    )
  }
  if best_res == 0.0 {
    return (x, best_res)
  }
  for _step = 0; _step < max_steps; _step = _step + 1 {
    let r = compensated_residual_vector(a, x, b)
    let dx = self.solve(r)
    let cand = add_vec(x, dx)
    if !is_finite_vector(cand) {
      break
    }
    let cand_res = relative_residual(a, cand, b)
    if !is_finite_val(cand_res) {
      break
    }
    if cand_res < best_res {
      x = cand
      best_res = cand_res
      if best_res <= tol {
        break
      }
    } else {
      break
    }
  }
  (x, best_res)
}
