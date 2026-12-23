// Round 7 adversarial audit: subnormal and extreme scaling across the
// v0.2.0/v0.3.0 modules, plus dedicated extreme-spectrum audits for
// `arnoldi_eigen` (skew-symmetric, repeated eigenvalues, defective Jordan
// block, zero matrix, cyclic permutation).

///|
fn r7_rejected(f : () -> Unit raise @err.SparseError) -> Bool {
  try {
    f()
    false
  } catch {
    _ => true
  }
}

///|
fn r7_tridiag_scaled(s : Double) -> @csr.Csr[Double] raise @err.SparseError {
  let z = 0.0
  let dense : Array[Double] = [
    2.0 * s,
    -s,
    z,
    z,
    -s,
    2.0 * s,
    -s,
    z,
    z,
    -s,
    2.0 * s,
    -s,
    z,
    z,
    -s,
    2.0 * s,
  ]
  @ops.from_dense(dense, 4, 4, x => x != 0.0)
}

///|
fn r7_max_abs_array(xs : Array[Double]) -> Double {
  let mut m = 0.0
  for v in xs {
    let a = Double::abs(v)
    if a > m {
      m = a
    }
  }
  m
}

///|
test "r7 subnormal 5e-324 scale invariance across v0.2/v0.3 routines" {
  let sub = 5.0e-324
  // AMD ignores values and only needs the pattern.
  let (ord_sub, perm_sub) = @reorder.reorder_amd(@ops.identity(4, sub))
  assert_true(@reorder.is_permutation(perm_sub, 4))
  assert_eq(ord_sub.nnz(), 4)
  // LU factor/solve/solve_multi/refactorize.
  let lu_sub = @solve.LuFactor::new(@ops.identity(2, sub))
  let lx = lu_sub.solve([sub, sub])
  assert_true(Double::abs(lx[0] - 1.0) < 1.0e-12)
  assert_true(Double::abs(lx[1] - 1.0) < 1.0e-12)
  let lxs = lu_sub.solve_multi([[sub, sub], [sub, sub]])
  assert_eq(lxs.length(), 2)
  assert_true(Double::abs(lxs[1][0] - 1.0) < 1.0e-12)
  let lu_sub_ref = lu_sub.refactorize(@ops.identity(2, sub))
  assert_true(Double::abs(lu_sub_ref.solve([sub, sub])[0] - 1.0) < 1.0e-12)
  let (ld, lsign) = lu_sub.log_abs_determinant()
  assert_true(@solve.is_finite_val(ld))
  assert_eq(lsign, 1)
  // IC(0) and ILUT on subnormal diagonal.
  let ic_sub = @solve.Ic0Precond::new(@ops.identity(2, sub))
  let iz = ic_sub.apply([sub, sub])
  assert_true(Double::abs(iz[0] - 1.0) < 1.0e-12)
  let il_sub = @solve.IlutPrecond::new(@ops.identity(2, sub))
  let lz = il_sub.apply([sub, sub])
  assert_true(Double::abs(lz[0] - 1.0) < 1.0e-12)
  // SSOR must reject the reciprocal overflow rather than returning Inf.
  assert_true(
    r7_rejected(() => {
      let _ = @solve.SsorPrecond::new(@ops.identity(2, sub))
    }),
  )
  // MINRES and LSQR subnormal systems must recover x = 1.
  let mr_sub = @solve.minres(@ops.identity(1, sub), [sub])
  assert_true(mr_sub.converged)
  assert_true(Double::abs(mr_sub.x[0] - 1.0) < 1.0e-12)
  let lsq_sub = @solve.lsqr(@ops.identity(1, sub), [sub])
  assert_true(lsq_sub.converged)
  assert_true(Double::abs(lsq_sub.x[0] - 1.0) < 1.0e-12)
  // Lanczos and shift-invert Lanczos on subnormal identity.
  let lan_sub = @eigen.lanczos(@ops.identity(2, sub), 1, tol=1.0e-10)
  assert_eq(lan_sub.values.length(), 1)
  assert_true(lan_sub.values[0] > 0.0)
  assert_true(Double::abs(lan_sub.values[0] - sub) <= sub)
  let lsi_sub = @eigen.lanczos_shift_invert(
    @ops.identity(2, sub),
    0.0,
    1,
    tol=1.0e-10,
  )
  assert_eq(lsi_sub.values.length(), 1)
  assert_true(lsi_sub.values[0] > 0.0)
  // Generalized Lanczos on subnormal pencil (A = sub*I, M = sub*I -> lambda=1).
  let gen_sub = @eigen.lanczos_generalized(
    @ops.identity(2, sub),
    @ops.identity(2, sub),
    1,
    tol=1.0e-10,
  )
  assert_eq(gen_sub.values.length(), 1)
  assert_true(Double::abs(gen_sub.values[0] - 1.0) < 1.0e-8)
  // Arnoldi on a subnormal nonsymmetric 2x2 matrix.
  let sub_mat = @csr.Csr::new(2, 2, [0, 2, 4], [0, 1, 0, 1], [
    sub,
    2.0 * sub,
    3.0 * sub,
    4.0 * sub,
  ])
  let ar_sub = @eigen.arnoldi_eigen(
    sub_mat,
    2,
    which=@eigen.WhichNonsym::LargestMagnitude,
    tol=1.0e-8,
  )
  assert_eq(ar_sub.values.length(), 2)
  // Subnormal eigenvalues are quantized to integer multiples of 5e-324.
  assert_true(Double::abs(ar_sub.values[0].re - 5.372281323269014 * sub) <= sub)
  assert_true(
    Double::abs(ar_sub.values[1].re + 0.3722813232690143 * sub) <= sub,
  )
}

///|
test "r7 extreme scaling 1e-250 and 1e+250 across v0.2/v0.3 routines" {
  let ones = [1.0, 1.0, 1.0, 1.0]
  for s in [1.0e-250, 1.0e250] {
    let a = r7_tridiag_scaled(s)
    let b = a.spmv(ones)
    // AMD preserves the pattern and produces a valid permutation.
    let (ord, perm) = @reorder.reorder_amd(a)
    assert_true(@reorder.is_permutation(perm, 4))
    assert_eq(ord.nnz(), a.nnz())
    // LU (natural and AMD), solve_multi, solve_transpose, refactorize.
    let f_nat = @solve.LuFactor::new(a)
    let f_amd = @solve.LuFactor::new_with_amd(a)
    for f in [f_nat, f_amd] {
      let x = f.solve(b)
      for v in x {
        assert_true(Double::abs(v - 1.0) < 1.0e-8)
      }
      let xm = f.solve_multi([b, b])
      assert_eq(xm.length(), 2)
      assert_true(Double::abs(xm[1][1] - 1.0) < 1.0e-8)
      let xt = f.solve_transpose(b)
      assert_true(Double::abs(xt[2] - 1.0) < 1.0e-8)
      let fr = f.refactorize(a)
      assert_true(Double::abs(fr.solve(b)[0] - 1.0) < 1.0e-8)
      let (ld, _sg) = f.log_abs_determinant()
      assert_true(@solve.is_finite_val(ld))
    }
    // IC(0) and ILUT.
    let ic = @solve.Ic0Precond::new(a)
    let iz = ic.apply(b)
    for v in iz {
      assert_true(Double::abs(v - 1.0) < 1.0e-8)
    }
    let il = @solve.IlutPrecond::new(a)
    let lz = il.apply(b)
    for v in lz {
      assert_true(Double::abs(v - 1.0) < 1.0e-8)
    }
    // SSOR apply stays finite.
    let ss = @solve.SsorPrecond::new(a, omega=1.2)
    let sz = ss.apply(b)
    assert_true(@solve.is_finite_vector(sz))
    assert_true(r7_max_abs_array(sz) > 0.0)
    // MINRES and LSQR recover x = [1, 1, 1, 1].
    let mr = @solve.minres(a, b)
    assert_true(mr.converged)
    for v in mr.x {
      assert_true(Double::abs(v - 1.0) < 1.0e-6)
    }
    let lr = @solve.lsqr(a, b)
    assert_true(lr.converged)
    for v in lr.x {
      assert_true(Double::abs(v - 1.0) < 1.0e-6)
    }
    // Rectangular LSQR at extreme scale.
    let col = @csr.Csr::new(2, 1, [0, 1, 2], [0, 0], [s, 2.0 * s])
    let lr_col = @solve.lsqr(col, [3.0 * s, 6.0 * s])
    assert_true(lr_col.converged)
    assert_true(Double::abs(lr_col.x[0] - 3.0) < 1.0e-6)
    // Lanczos, shift-invert Lanczos, generalized Lanczos, and generalized
    // shift-invert Lanczos on the scaled tridiagonal SPD matrix.
    let lan = @eigen.lanczos(
      a,
      2,
      which=@eigen.WhichEigen::SmallestAlgebraic,
      tol=1.0e-8,
    )
    assert_eq(lan.values.length(), 2)
    assert_true(Double::abs(lan.values[0] / s - 0.3819660112501051) < 1.0e-4)
    assert_true(Double::abs(lan.values[1] / s - 1.381966011250105) < 1.0e-4)
    let lsi = @eigen.lanczos_shift_invert(a, 0.0, 1, tol=1.0e-8)
    assert_eq(lsi.values.length(), 1)
    assert_true(Double::abs(lsi.values[0] / s - 0.3819660112501051) < 1.0e-3)
    let m_id = @ops.identity(4, 1.0)
    let gen = @eigen.lanczos_generalized(
      a,
      m_id,
      2,
      which=@eigen.WhichEigen::SmallestAlgebraic,
      tol=1.0e-8,
    )
    assert_eq(gen.values.length(), 2)
    assert_true(Double::abs(gen.values[0] / s - 0.3819660112501051) < 1.0e-4)
    assert_true(Double::abs(gen.values[1] / s - 1.381966011250105) < 1.0e-4)
    let gsi = @eigen.lanczos_generalized_shift_invert(
      a,
      m_id,
      0.0,
      1,
      tol=1.0e-8,
    )
    assert_eq(gsi.values.length(), 1)
    assert_true(Double::abs(gsi.values[0] / s - 0.3819660112501051) < 1.0e-3)
    // Arnoldi on a scaled nonsymmetric 2x2 matrix.
    let nm = @csr.Csr::new(2, 2, [0, 2, 4], [0, 1, 0, 1], [
      s,
      2.0 * s,
      3.0 * s,
      4.0 * s,
    ])
    let ar = @eigen.arnoldi_eigen(nm, 2, which=@eigen.WhichNonsym::LargestReal)
    let r0 = ar.values[0].re / s
    let r1 = ar.values[1].re / s
    assert_true(Double::abs(r0 - 5.372281323269014) < 1.0e-2)
    assert_true(Double::abs(r1 + 0.3722813232690143) < 1.0e-2)
  }
}

///|
test "r7 arnoldi_eigen extreme spectra: skew, repeated, Jordan, zero, cyclic" {
  // 1. Pure skew-symmetric 4x4: block rotations with rates 2 and 3.
  // Eigenvalues are +-2i and +-3i.
  let skew = @csr.Csr::new(4, 4, [0, 2, 4, 6, 8], [0, 1, 0, 1, 2, 3, 2, 3], [
    0.0, -2.0, 2.0, 0.0, 0.0, -3.0, 3.0, 0.0,
  ])
  let rskew = @eigen.arnoldi_eigen(
    skew,
    4,
    which=@eigen.WhichNonsym::LargestMagnitude,
    tol=1.0e-9,
  )
  assert_eq(rskew.converged, 4)
  assert_true(Double::abs(rskew.values[0].abs() - 3.0) < 1.0e-7)
  assert_true(Double::abs(rskew.values[1].abs() - 3.0) < 1.0e-7)
  assert_true(Double::abs(rskew.values[2].abs() - 2.0) < 1.0e-7)
  assert_true(Double::abs(rskew.values[3].abs() - 2.0) < 1.0e-7)
  for i = 0; i < 4; i = i + 1 {
    assert_true(Double::abs(rskew.values[i].re) < 1.0e-7)
    assert_true(rskew.residuals[i] < 1.0e-7)
  }
  // 2. Repeated eigenvalues: diag(2, 2, -1, -1).
  let rep = @csr.Csr::new(4, 4, [0, 1, 2, 3, 4], [0, 1, 2, 3], [
    2.0, 2.0, -1.0, -1.0,
  ])
  let rrep = @eigen.arnoldi_eigen(
    rep,
    4,
    which=@eigen.WhichNonsym::LargestReal,
    tol=1.0e-9,
  )
  assert_eq(rrep.converged, 4)
  assert_true(Double::abs(rrep.values[0].re - 2.0) < 1.0e-7)
  assert_true(Double::abs(rrep.values[1].re - 2.0) < 1.0e-7)
  assert_true(Double::abs(rrep.values[2].re + 1.0) < 1.0e-7)
  assert_true(Double::abs(rrep.values[3].re + 1.0) < 1.0e-7)
  for i = 0; i < 4; i = i + 1 {
    assert_true(rrep.residuals[i] < 1.0e-7)
  }
  // 3. Defective Jordan block J_4(3): diagonal 3, superdiagonal 1.
  let jordan = @csr.Csr::new(4, 4, [0, 2, 4, 6, 7], [0, 1, 1, 2, 2, 3, 3], [
    3.0, 1.0, 3.0, 1.0, 3.0, 1.0, 3.0,
  ])
  let rj = @eigen.arnoldi_eigen(
    jordan,
    4,
    which=@eigen.WhichNonsym::LargestReal,
    tol=1.0e-8,
  )
  assert_eq(rj.values.length(), 4)
  // Defective eigenvalues are ill-conditioned: rounding eps perturbs a 4x4
  // Jordan block by ~eps^(1/4) ~ 1e-4, splitting 3 into 3 +- ~1e-4 i.
  for i = 0; i < 4; i = i + 1 {
    assert_true(Double::abs(rj.values[i].re - 3.0) < 5.0e-4)
    assert_true(Double::abs(rj.values[i].im) < 5.0e-4)
    assert_true(@solve.is_finite_val(rj.residuals[i]))
    assert_true(rj.residuals[i] < 1.0e-8)
  }
  // 4. Zero matrix: all eigenvalues 0 with zero residual.
  let z4 = @csr.Csr::new(4, 4, [0, 0, 0, 0, 0], [], [])
  let rz = @eigen.arnoldi_eigen(z4, 2, tol=1.0e-10)
  assert_eq(rz.converged, 2)
  for i = 0; i < 2; i = i + 1 {
    assert_eq(rz.values[i].abs(), 0.0)
    assert_eq(rz.residuals[i], 0.0)
  }
  // 5. 5x5 cyclic permutation: eigenvalues are the 5th roots of unity.
  let cyc = @csr.Csr::new(5, 5, [0, 1, 2, 3, 4, 5], [1, 2, 3, 4, 0], [
    1.0, 1.0, 1.0, 1.0, 1.0,
  ])
  let rcyc = @eigen.arnoldi_eigen(
    cyc,
    5,
    which=@eigen.WhichNonsym::LargestMagnitude,
    tol=1.0e-9,
  )
  assert_eq(rcyc.converged, 5)
  let roots : Array[@eigen.ComplexEigen] = [
    { re: 1.0, im: 0.0, },
    {
      re: @math.cos(2.0 * @math.PI / 5.0),
      im: @math.sin(2.0 * @math.PI / 5.0),
    },
    {
      re: @math.cos(4.0 * @math.PI / 5.0),
      im: @math.sin(4.0 * @math.PI / 5.0),
    },
    {
      re: @math.cos(4.0 * @math.PI / 5.0),
      im: -@math.sin(4.0 * @math.PI / 5.0),
    },
    {
      re: @math.cos(2.0 * @math.PI / 5.0),
      im: -@math.sin(2.0 * @math.PI / 5.0),
    },
  ]
  for root in roots {
    let mut best = 1.0e9
    for v in rcyc.values {
      let d = @solve.hypot(v.re - root.re, v.im - root.im)
      if d < best {
        best = d
      }
    }
    assert_true(best < 1.0e-7)
  }
  for i = 0; i < 5; i = i + 1 {
    assert_true(rcyc.residuals[i] < 1.0e-7)
    assert_true(Double::abs(rcyc.values[i].abs() - 1.0) < 1.0e-7)
  }
}
