// Unit tests for LuFactor::solve_refined iterative refinement.

///|
fn refined_pascal_matrix(n : Int32) -> @csr.Csr[Double] raise @err.SparseError {
  let coo : @coo.Coo[Double] = @coo.Coo::empty(n, n)
  for i = 0; i < n; i = i + 1 {
    for j = 0; j < n; j = j + 1 {
      let mut c = 1.0
      for k = 1; k <= i; k = k + 1 {
        c = c * (j + k).to_double() / k.to_double()
      }
      coo.push(i, j, c)
    }
  }
  coo.to_csr()
}

///|
fn refined_max_error(x : Array[Double], exact : Double) -> Double {
  let mut worst = 0.0
  for v in x {
    let d = Double::abs(v - exact)
    if d > worst {
      worst = d
    }
  }
  worst
}

///|
test "solve_refined improves accuracy over a single LU solve on ill-conditioned Pascal matrix" {
  // Symmetric Pascal matrix has exact integer entries and growing condition
  // number; b = A * ones is computed without rounding for small n.
  let n = 7
  let a = refined_pascal_matrix(n)
  let x_true : Array[Double] = Array::make(n, 1.0)
  let b = a.spmv(x_true)
  let f = @solve.LuFactor::new(a)
  let x0 = f.solve(b)
  let r0 = @solve.relative_residual(a, x0, b)
  let e0 = refined_max_error(x0, 1.0)
  let (xr, rr) = f.solve_refined(a, b, max_steps=3)
  let e1 = refined_max_error(xr, 1.0)
  assert_true(rr < r0)
  assert_true(e1 * 10.0 < e0)
  assert_true(e1 < 1.0e-10)
  assert_true(Double::abs(rr - @solve.relative_residual(a, xr, b)) < 1.0e-15)
  // max_steps = 0 returns the single-solve solution and its residual.
  let (x_none, r_none) = f.solve_refined(a, b, max_steps=0)
  assert_true(r_none == r0)
  for i = 0; i < n; i = i + 1 {
    assert_true(x_none[i] == x0[i])
  }
  // One step already suffices to reduce the residual.
  let (_, r_one) = f.solve_refined(a, b, max_steps=1)
  assert_true(r_one <= rr)
}

///|
test "solve_refined validates dimensions, parameters, and non-finite inputs" {
  let a = refined_pascal_matrix(4)
  let f = @solve.LuFactor::new(a)
  let b = a.spmv([1.0, 1.0, 1.0, 1.0])
  let bad_dim = try {
    let other = refined_pascal_matrix(3)
    let _ = f.solve_refined(other, [1.0, 2.0, 3.0])
    false
  } catch {
    @err.SparseError::DimensionMismatch(_) => true
    _ => false
  }
  assert_true(bad_dim)
  let bad_b = try {
    let _ = f.solve_refined(a, [1.0, 2.0])
    false
  } catch {
    @err.SparseError::DimensionMismatch(_) => true
    _ => false
  }
  assert_true(bad_b)
  let bad_steps = try {
    let _ = f.solve_refined(a, b, max_steps=-1)
    false
  } catch {
    @err.SparseError::DimensionMismatch(_) => true
    _ => false
  }
  assert_true(bad_steps)
  let bad_tol = try {
    let _ = f.solve_refined(a, b, tol=0.0)
    false
  } catch {
    @err.SparseError::DimensionMismatch(_) => true
    _ => false
  }
  assert_true(bad_tol)
  let bad_tol_nan = try {
    let _ = f.solve_refined(a, b, tol=0.0 / 0.0)
    false
  } catch {
    @err.SparseError::DimensionMismatch(_) => true
    _ => false
  }
  assert_true(bad_tol_nan)
  let bad_rhs = try {
    let _ = f.solve_refined(a, [1.0, 0.0 / 0.0, 0.0, 0.0])
    false
  } catch {
    @err.SparseError::UnsupportedMatrix(_) => true
    _ => false
  }
  assert_true(bad_rhs)
}
