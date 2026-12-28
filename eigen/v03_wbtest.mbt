///|
test "hessenberg_schur satisfies H Z = Z T and orthogonality including cyclic shifts" {
  // 5x5 cyclic permutation matrix (eigenvalues are 5th roots of unity).
  let n = 5
  let h : Array[Double] = Array::make(n * n, 0.0)
  for i = 0; i < n - 1; i = i + 1 {
    h[(i + 1) * n + i] = 1.0
  }
  h[n - 1] = 1.0
  let (t, z, wr, wi) = hessenberg_schur(h, n)
  // Check Z^T Z = I.
  for i = 0; i < n; i = i + 1 {
    for j = 0; j < n; j = j + 1 {
      let mut s = 0.0
      for k = 0; k < n; k = k + 1 {
        s = s + z[k * n + i] * z[k * n + j]
      }
      let target = if i == j { 1.0 } else { 0.0 }
      assert_true(Double::abs(s - target) < 1.0e-12)
    }
  }
  // Check H Z = Z T.
  let mut max_err = 0.0
  for i = 0; i < n; i = i + 1 {
    for j = 0; j < n; j = j + 1 {
      let mut lhs = 0.0
      let mut rhs = 0.0
      for k = 0; k < n; k = k + 1 {
        lhs = lhs + h[i * n + k] * z[k * n + j]
        rhs = rhs + z[i * n + k] * t[k * n + j]
      }
      let d = Double::abs(lhs - rhs)
      if d > max_err {
        max_err = d
      }
    }
  }
  assert_true(max_err < 1.0e-12)
  // All 5th roots of unity have modulus 1.
  for i = 0; i < n; i = i + 1 {
    assert_true(Double::abs(@solve.hypot(wr[i], wi[i]) - 1.0) < 1.0e-12)
  }
}

///|
test "arnoldi_eigen recovers real and complex conjugate eigenpairs accurately" {
  // Block diagonal of 2x2 rotation/scaling [[1, -2], [2, 1]] (1 +- 2i) and
  // a tridiagonal nonsymmetric block.
  let n = 10
  let rp : Array[Int32] = Array::make(n + 1, 0)
  let ci : Array[Int32] = []
  let va : Array[Double] = []
  // Block (0, 1): [[1, -3], [3, 1]] -> 1 +- 3i (|lambda| = sqrt(10) ≈ 3.1623).
  ci.push(0)
  va.push(1.0)
  ci.push(1)
  va.push(-3.0)
  rp[1] = ci.length()
  ci.push(0)
  va.push(3.0)
  ci.push(1)
  va.push(1.0)
  rp[2] = ci.length()
  // Diagonal + skew-bidiagonal tail with smaller eigenvalues.
  for i = 2; i < n; i = i + 1 {
    if i > 2 {
      ci.push(i - 1)
      va.push(0.25)
    }
    ci.push(i)
    va.push(-0.5 - 0.1 * i.to_double())
    if i + 1 < n {
      ci.push(i + 1)
      va.push(-0.2)
    }
    rp[i + 1] = ci.length()
  }
  let a = @csr.Csr::new(n, n, rp, ci, va)
  let res = arnoldi_eigen(
    a,
    2,
    which=WhichNonsym::LargestMagnitude,
    tol=1.0e-10,
  )
  assert_eq(res.converged, 2)
  for i = 0; i < 2; i = i + 1 {
    assert_true(Double::abs(res.values[i].re - 1.0) < 1.0e-10)
    assert_true(Double::abs(Double::abs(res.values[i].im) - 3.0) < 1.0e-10)
    assert_true(res.residuals[i] < 1.0e-10)
  }
  // Check SmallestReal picks the most negative real eigenvalue.
  let lo = arnoldi_eigen(a, 1, which=WhichNonsym::SmallestReal, tol=1.0e-10)
  assert_eq(lo.converged, 1)
  assert_true(lo.values[0].re < -1.0)
  assert_true(lo.residuals[0] < 1.0e-10)
}

///|
test "lanczos_generalized and shift-invert match analytical generalized spectrum" {
  // 1D Dirichlet Laplacian A with non-uniform diagonal mass matrix M.
  let n = 16
  let arp : Array[Int32] = Array::make(n + 1, 0)
  let aci : Array[Int32] = []
  let ava : Array[Double] = []
  let mrp : Array[Int32] = Array::make(n + 1, 0)
  let mci : Array[Int32] = []
  let mva : Array[Double] = []
  for i = 0; i < n; i = i + 1 {
    if i > 0 {
      aci.push(i - 1)
      ava.push(-1.0)
    }
    aci.push(i)
    ava.push(2.0)
    if i + 1 < n {
      aci.push(i + 1)
      ava.push(-1.0)
    }
    arp[i + 1] = aci.length()
    mci.push(i)
    mva.push(2.0)
    mrp[i + 1] = mci.length()
  }
  let a = @csr.Csr::new(n, n, arp, aci, ava)
  let m = @csr.Csr::new(n, n, mrp, mci, mva)
  // Exact eigenvalues of A x = lambda (2 I) x are 1 - cos(k pi / (n + 1)).
  let res = lanczos_generalized(
    a,
    m,
    3,
    which=WhichEigen::SmallestAlgebraic,
    tol=1.0e-10,
  )
  assert_eq(res.converged, 3)
  for k = 0; k < 3; k = k + 1 {
    let exact = 1.0 -
      @math.cos((k + 1).to_double() * @math.PI / (n + 1).to_double())
    assert_true(Double::abs(res.values[k] - exact) < 1.0e-9)
    assert_true(res.residuals[k] < 1.0e-9)
    // Verify M-orthonormality v_k^T M v_k = 1.
    let mv = m.spmv(res.vectors[k])
    assert_true(Double::abs(@solve.dot(res.vectors[k], mv) - 1.0) < 1.0e-10)
  }
  // Shift-and-invert near lambda = 0.5.
  let si = lanczos_generalized_shift_invert(a, m, 0.5, 2, tol=1.0e-10)
  assert_eq(si.converged, 2)
  for i = 0; i < 2; i = i + 1 {
    assert_true(si.residuals[i] < 1.0e-9)
    let mv = m.spmv(si.vectors[i])
    assert_true(Double::abs(@solve.dot(si.vectors[i], mv) - 1.0) < 1.0e-10)
  }
}
