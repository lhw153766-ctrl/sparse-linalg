// Tests for Gilbert-Peierls sparse LU factorization with partial pivoting.

///|
fn lu_max_diff(a : Array[Double], b : Array[Double]) -> Double {
  let mut worst = 0.0
  for i = 0; i < a.length(); i = i + 1 {
    let d = Double::abs(a[i] - b[i])
    if d > worst {
      worst = d
    }
  }
  worst
}

///|
test "lu handles empty and 1x1 systems" {
  let empty : @csr.Csr[Double] = @csr.Csr::new(0, 0, [0], [], [])
  let f0 = @solve.LuFactor::new(empty)
  inspect(f0.n(), content="0")
  inspect(f0.nnz(), content="0")
  debug_inspect(f0.log_abs_determinant(), content="(0, 1)")
  debug_inspect(f0.solve([]), content="[]")
  let one : @csr.Csr[Double] = @csr.Csr::new(1, 1, [0, 1], [0], [-4.0])
  let f1 = @solve.LuFactor::new(one)
  let x1 = f1.solve([12.0])
  inspect(Double::abs(x1[0] + 3.0) < 1.0e-14, content="true")
  let (ld, sg) = f1.log_abs_determinant()
  inspect(sg, content="-1")
  inspect(Double::abs(ld - @math.ln(4.0)) < 1.0e-14, content="true")
}

///|
test "lu pivots across zero diagonals (anti-diagonal matrix)" {
  // [[0, 0, 2], [0, 5, 1], [3, -1, 0]]
  // det = -2 * 5 * 3 = -30
  let a : @csr.Csr[Double] = @csr.Csr::new(
    3,
    3,
    [0, 1, 3, 5],
    [2, 1, 2, 0, 1],
    [2.0, 5.0, 1.0, 3.0, -1.0],
  )
  let x_true = [2.0, -1.0, 4.0]
  let b = a.spmv(x_true)
  let fac = @solve.LuFactor::new(a)
  let x = fac.solve(b)
  inspect(lu_max_diff(x, x_true) < 1.0e-13, content="true")
  let (ld, sg) = fac.log_abs_determinant()
  inspect(sg, content="-1")
  inspect(Double::abs(ld - @math.ln(30.0)) < 1.0e-13, content="true")
  // Verify transpose solve against CSC transpose multiply.
  let bt = @csc.Csc::from_csr(a).spmv_transpose(x_true)
  let xt = fac.solve_transpose(bt)
  inspect(lu_max_diff(xt, x_true) < 1.0e-13, content="true")
}

///|
test "lu solves non-symmetric advection-diffusion and indefinite saddle point" {
  // 4x4 non-symmetric tridiagonal with strong advection.
  let a : @csr.Csr[Double] = @csr.Csr::new(
    4,
    4,
    [0, 2, 5, 8, 10],
    [0, 1, 0, 1, 2, 1, 2, 3, 2, 3],
    [4.0, -0.5, -2.5, 4.0, -0.5, -2.5, 4.0, -0.5, -2.5, 4.0],
  )
  let b = [1.0, 2.0, -1.0, 3.0]
  let x = @solve.solve_lu(a, b)
  inspect(@solve.relative_residual(a, x, b) < 1.0e-13, content="true")
  let fac = @solve.LuFactor::new_with_amd(a)
  let bt = [2.0, -3.0, 4.0, 1.0]
  let xt = fac.solve_transpose(bt)
  let check_bt = @csc.Csc::from_csr(a).spmv_transpose(xt)
  inspect(lu_max_diff(check_bt, bt) < 1.0e-13, content="true")
  // Symmetric indefinite 2x2 saddle point with zero (2,2) block:
  // [[2, 1, 1], [1, 3, -1], [1, -1, 0]]
  let s : @csr.Csr[Double] = @csr.Csr::new(
    3,
    3,
    [0, 3, 6, 8],
    [0, 1, 2, 0, 1, 2, 0, 1],
    [2.0, 1.0, 1.0, 1.0, 3.0, -1.0, 1.0, -1.0],
  )
  let x_ref = [1.5, -0.5, 2.0]
  let bs = s.spmv(x_ref)
  let xs = @solve.LuFactor::new(s).solve(bs)
  inspect(lu_max_diff(xs, x_ref) < 1.0e-13, content="true")
}

///|
test "lu with amd drastically reduces fill-in on arrow matrix" {
  let n = 25
  let rp : Array[Int32] = Array::make(n + 1, 0)
  let ci : Array[Int32] = []
  let va : Array[Double] = []
  // Row 0 connects to every column.
  for j = 0; j < n; j = j + 1 {
    ci.push(j)
    va.push(if j == 0 { 40.0 } else { -1.0 })
  }
  rp[1] = ci.length()
  // Rows 1..n-1 connect to column 0 and themselves (slightly asymmetric).
  for i = 1; i < n; i = i + 1 {
    ci.push(0)
    va.push(-0.8)
    ci.push(i)
    va.push(10.0)
    rp[i + 1] = ci.length()
  }
  let a : @csr.Csr[Double] = @csr.Csr::new(n, n, rp, ci, va)
  let f_nat = @solve.LuFactor::new(a)
  let f_amd = @solve.LuFactor::new_with_amd(a)
  inspect(f_amd.nnz() < f_nat.nnz() / 2, content="true")
  let x_true : Array[Double] = Array::makei(n, i => (i + 1).to_double() * 0.5)
  let b = a.spmv(x_true)
  inspect(lu_max_diff(f_amd.solve(b), x_true) < 1.0e-12, content="true")
  let bt = @csc.Csc::from_csr(a).spmv_transpose(x_true)
  inspect(
    lu_max_diff(f_amd.solve_transpose(bt), x_true) < 1.0e-12,
    content="true",
  )
  // Check exact determinant ratio matches between natural and AMD LU.
  let (ld1, s1) = f_nat.log_abs_determinant()
  let (ld2, s2) = f_amd.log_abs_determinant()
  inspect(s1 == s2, content="true")
  inspect(Double::abs(ld1 - ld2) < 1.0e-11, content="true")
}

///|
test "lu rejects singular, non-square, and invalid pivot_tol inputs" {
  let sing : @csr.Csr[Double] = @csr.Csr::new(2, 2, [0, 2, 4], [0, 1, 0, 1], [
    1.0, 2.0, 2.0, 4.0,
  ])
  let mut got_sing = false
  try {
    let _ = @solve.LuFactor::new(sing)
  } catch {
    @err.SparseError::SingularPivot(_, _) => got_sing = true
    _ => ()
  }
  inspect(got_sing, content="true")
  let rect : @csr.Csr[Double] = @csr.Csr::new(2, 3, [0, 1, 2], [0, 1], [
    1.0, 2.0,
  ])
  let mut got_ns = false
  try {
    let _ = @solve.LuFactor::new(rect)
  } catch {
    @err.SparseError::NotSquare(2, 3) => got_ns = true
    _ => ()
  }
  inspect(got_ns, content="true")
  let mut got_tol = false
  try {
    let id : @csr.Csr[Double] = @csr.Csr::new(1, 1, [0, 1], [0], [1.0])
    let _ = @solve.LuFactor::new(id, pivot_tol=0.0)
  } catch {
    @err.SparseError::DimensionMismatch(_) => got_tol = true
    _ => ()
  }
  inspect(got_tol, content="true")
}
