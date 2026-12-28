// Unit tests for sparse symmetric indefinite LDL^T factorization.

///|
fn ldlt_max_diff(a : Array[Double], b : Array[Double]) -> Double {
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
fn ldlt_csr_from_triplets(
  n : Int32,
  entries : Array[(Int32, Int32, Double)],
) -> @csr.Csr[Double] raise @err.SparseError {
  let coo : @coo.Coo[Double] = @coo.Coo::empty(n, n)
  for e in entries {
    coo.push(e.0, e.1, e.2)
  }
  coo.to_csr()
}

///|
test "LDLT factors and solves 2x2 symmetric indefinite matrix" {
  let a = ldlt_csr_from_triplets(2, [
    (0, 0, 2.0),
    (0, 1, 1.0),
    (1, 0, 1.0),
    (1, 1, -3.0),
  ])
  let f = @solve.LdltFactor::new(a)
  assert_eq(f.n(), 2)
  let x_true = [1.5, -0.5]
  let b = a.spmv(x_true)
  let x = f.solve(b)
  assert_true(ldlt_max_diff(x, x_true) < 1.0e-13)
  assert_true(@solve.relative_residual(a, x, b) < 1.0e-14)
  let (pos, neg, zero) = f.inertia()
  assert_eq(pos, 1)
  assert_eq(neg, 1)
  assert_eq(zero, 0)
  let (ld, sg) = f.log_abs_determinant()
  assert_eq(sg, -1)
  assert_true(Double::abs(ld - @math.ln(7.0)) < 1.0e-14)
  // L has unit diagonal plus one strict entry, D has two entries.
  assert_eq(f.nnz(), 5)
}

///|
test "LDLT handles saddle-point matrix with zero trailing diagonal and AMD" {
  let a = ldlt_csr_from_triplets(3, [
    (0, 0, 2.0),
    (0, 1, 1.0),
    (0, 2, 1.0),
    (1, 0, 1.0),
    (1, 1, 3.0),
    (1, 2, -1.0),
    (2, 0, 1.0),
    (2, 1, -1.0),
    (2, 2, 0.0),
  ])
  for
    f in [
      @solve.LdltFactor::new(a),
      @solve.LdltFactor::new_checked(a),
      @solve.LdltFactor::new_with_amd(a),
    ] {
    let x_true = [1.5, -0.5, 2.0]
    let b = a.spmv(x_true)
    let x = f.solve(b)
    assert_true(ldlt_max_diff(x, x_true) < 1.0e-12)
    assert_true(@solve.relative_residual(a, x, b) < 1.0e-13)
    let (pos, neg, zero) = f.inertia()
    assert_eq(pos, 2)
    assert_eq(neg, 1)
    assert_eq(zero, 0)
    let (ld, sg) = f.log_abs_determinant()
    assert_eq(sg, -1)
    assert_true(Double::abs(ld - @math.ln(7.0)) < 1.0e-12)
  }
}

///|
test "LDLT supports diagonal, empty, and multiple right-hand sides" {
  let diag = ldlt_csr_from_triplets(3, [(0, 0, 2.0), (1, 1, -3.0), (2, 2, 5.0)])
  let f = @solve.LdltFactor::new(diag)
  let (pos, neg, _) = f.inertia()
  assert_eq(pos, 2)
  assert_eq(neg, 1)
  let (ld, sg) = f.log_abs_determinant()
  assert_eq(sg, -1)
  assert_true(Double::abs(ld - @math.ln(30.0)) < 1.0e-14)
  // Diagonal matrix: L stores three unit diagonal entries, D three pivots.
  assert_eq(f.nnz(), 6)
  let bs = [[2.0, -6.0, 10.0], [-4.0, 3.0, 0.0]]
  let xs = f.solve_multi(bs)
  assert_eq(xs.length(), 2)
  assert_true(ldlt_max_diff(xs[0], [1.0, 2.0, 2.0]) < 1.0e-14)
  assert_true(ldlt_max_diff(xs[1], [-2.0, -1.0, 0.0]) < 1.0e-14)
  let empty : @csr.Csr[Double] = @csr.Csr::new(0, 0, [0], [], [])
  let fe = @solve.LdltFactor::new(empty)
  assert_eq(fe.n(), 0)
  assert_eq(fe.nnz(), 0)
  debug_inspect(fe.inertia(), content="(0, 0, 0)")
  debug_inspect(fe.log_abs_determinant(), content="(0, 1)")
  debug_inspect(fe.solve([]), content="[]")
}

///|
test "LDLT AMD reduces fill on symmetric arrow matrix" {
  let n = 25
  let entries : Array[(Int32, Int32, Double)] = [(0, 0, 40.0)]
  for j = 1; j < n; j = j + 1 {
    entries.push((0, j, -1.0))
    entries.push((j, 0, -1.0))
    entries.push((j, j, 10.0))
  }
  let a = ldlt_csr_from_triplets(n, entries)
  let f_nat = @solve.LdltFactor::new(a)
  let f_amd = @solve.LdltFactor::new_with_amd(a)
  assert_true(f_amd.nnz() < f_nat.nnz() / 2)
  let x_true : Array[Double] = Array::makei(n, i => (i + 1).to_double() * 0.25)
  let b = a.spmv(x_true)
  let x_nat = f_nat.solve(b)
  let x_amd = f_amd.solve(b)
  assert_true(ldlt_max_diff(x_nat, x_true) < 1.0e-11)
  assert_true(ldlt_max_diff(x_amd, x_true) < 1.0e-11)
  assert_true(@solve.relative_residual(a, x_amd, b) < 1.0e-11)
}

///|
test "LDLT validates symmetry, finiteness, shape, pivots, and solve inputs" {
  let asym = ldlt_csr_from_triplets(2, [
    (0, 0, 2.0),
    (0, 1, 1.0),
    (1, 0, 2.0),
    (1, 1, -3.0),
  ])
  let bad_sym = try {
    let _ = @solve.LdltFactor::new_checked(asym)
    false
  } catch {
    @err.SparseError::UnsupportedMatrix(_) => true
    _ => false
  }
  assert_true(bad_sym)
  // Half-stored symmetric matrix is accepted by the unchecked constructor.
  let half = @csr.Csr::new(2, 2, [0, 2, 3], [0, 1, 1], [2.0, 1.0, -3.0])
  let fh = @solve.LdltFactor::new(half)
  let xh = fh.solve([2.5, 3.0])
  assert_true(ldlt_max_diff(xh, [1.5, -0.5]) < 1.0e-13)
  let bad_shape = try {
    let _ = @solve.LdltFactor::new(
      @csr.Csr::new(2, 3, [0, 1, 2], [0, 0], [1.0, 1.0]),
    )
    false
  } catch {
    @err.SparseError::NotSquare(_, _) => true
    _ => false
  }
  assert_true(bad_shape)
  let bad_nan = try {
    let _ = @solve.LdltFactor::new(
      @csr.Csr::new(1, 1, [0, 1], [0], [0.0 / 0.0]),
    )
    false
  } catch {
    @err.SparseError::UnsupportedMatrix(_) => true
    _ => false
  }
  assert_true(bad_nan)
  // Nonsingular symmetric matrix with all-zero diagonal needs a 2x2 pivot,
  // which diagonal LDL^T rejects as a zero pivot.
  let zero_pivot = try {
    let _ = @solve.LdltFactor::new(
      @csr.Csr::new(2, 2, [0, 1, 2], [1, 0], [1.0, 1.0]),
    )
    false
  } catch {
    @err.SparseError::SingularPivot(_, _) => true
    _ => false
  }
  assert_true(zero_pivot)
  let f = @solve.LdltFactor::new(
    ldlt_csr_from_triplets(2, [(0, 0, 2.0), (1, 1, 3.0)]),
  )
  let bad_len = try {
    let _ = f.solve([1.0])
    false
  } catch {
    @err.SparseError::DimensionMismatch(_) => true
    _ => false
  }
  assert_true(bad_len)
  let bad_rhs = try {
    let _ = f.solve([1.0, 0.0 / 0.0])
    false
  } catch {
    @err.SparseError::UnsupportedMatrix(_) => true
    _ => false
  }
  assert_true(bad_rhs)
}
