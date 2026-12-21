// Round 6 adversarial audit: exercises v0.2.0 and v0.3.0 modules
// (AMD, sparse LU + refactorize/solve_multi, IC(0), ILUT, SSOR, MINRES, LSQR,
// Lanczos, generalized Lanczos, and Arnoldi) on degenerate and ill-posed inputs.

///|
fn r6_is_err_lu(f : () -> Unit raise @err.SparseError) -> Bool {
  try {
    f()
    false
  } catch {
    _ => true
  }
}

///|
test "r6 AMD and sparse LU handle empty, 1x1, singular, and invalid pivot_tol" {
  // Empty 0x0 matrix.
  let empty = @csr.Csr::new(0, 0, [0], [], [])
  let (e_ord, e_perm) = @reorder.reorder_amd(empty)
  assert_eq(e_ord.nnz(), 0)
  assert_eq(e_perm.length(), 0)
  let ef = @solve.LuFactor::new_with_amd(empty)
  assert_eq(ef.solve([]), [])
  assert_eq(ef.solve_transpose([]), [])
  assert_eq(ef.log_abs_determinant(), (0.0, 1))
  // 1x1 matrix.
  let one = @ops.identity(1, -3.5)
  let of = @solve.LuFactor::new_with_amd(one)
  let ox = of.solve([7.0])
  assert_true(Double::abs(ox[0] + 2.0) < 1.0e-14)
  assert_eq(of.log_abs_determinant().1, -1)
  // Singular matrix must raise.
  let sing = @csr.Csr::new(2, 2, [0, 2, 4], [0, 1, 0, 1], [1.0, 2.0, 2.0, 4.0])
  assert_true(
    r6_is_err_lu(() => {
      let _ = @solve.LuFactor::new_with_amd(sing)
    }),
  )
  // Rectangular LU rejected.
  let rect = @csr.Csr::new(2, 3, [0, 1, 2], [0, 1], [1.0, 1.0])
  assert_true(
    r6_is_err_lu(() => {
      let _ = @solve.LuFactor::new(rect)
    }),
  )
  // Invalid pivot_tol rejected.
  assert_true(
    r6_is_err_lu(() => {
      let _ = @solve.LuFactor::new(one, pivot_tol=0.0)
    }),
  )
  assert_true(
    r6_is_err_lu(() => {
      let _ = @solve.LuFactor::new(one, pivot_tol=1.5)
    }),
  )
  // NaN entry rejected.
  let nan_m = @ops.identity(1, 0.0 / 0.0)
  assert_true(
    r6_is_err_lu(() => {
      let _ = @solve.LuFactor::new_with_amd(nan_m)
    }),
  )
  // refactorize dimension mismatch rejected.
  assert_true(
    r6_is_err_lu(() => {
      let _ = of.refactorize(@ops.identity(2, 1.0))
    }),
  )
}

///|
test "r6 IC(0), ILUT, and SSOR reject invalid inputs and handle 1x1 cleanly" {
  let one = @ops.identity(1, 2.0)
  assert_true(
    Double::abs(@solve.Ic0Precond::new(one).apply([4.0])[0] - 2.0) < 1.0e-14,
  )
  assert_eq(@solve.IlutPrecond::new(one).apply([4.0]), [2.0])
  assert_eq(@solve.SsorPrecond::new(one, omega=1.0).apply([4.0]), [2.0])
  // SSOR omega out of (0, 2).
  assert_true(
    r6_is_err_lu(() => {
      let _ = @solve.SsorPrecond::new(one, omega=0.0)
    }),
  )
  assert_true(
    r6_is_err_lu(() => {
      let _ = @solve.SsorPrecond::new(one, omega=2.0)
    }),
  )
  // Zero diagonal rejected by SSOR.
  let zdiag = @csr.Csr::new(2, 2, [0, 1, 2], [1, 0], [1.0, 1.0])
  assert_true(
    r6_is_err_lu(() => {
      let _ = @solve.SsorPrecond::new(zdiag)
    }),
  )
  // Non-finite input to apply rejected.
  let ssor = @solve.SsorPrecond::new(one)
  assert_true(
    r6_is_err_lu(() => {
      let _ = ssor.apply([1.0 / 0.0])
    }),
  )
  // Negative definite rejected by IC(0) without shift.
  let neg = @ops.identity(2, -1.0)
  assert_true(
    r6_is_err_lu(() => {
      let _ = @solve.Ic0Precond::new(neg)
    }),
  )
  // Unknown preconditioner name rejected.
  assert_true(
    r6_is_err_lu(() => {
      let _ = @solve.Precond::for_matrix("bogus", one)
    }),
  )
}

///|
test "r6 MINRES and LSQR reject invalid matrices/preconds and solve edge cases" {
  // Asymmetric matrix rejected by MINRES.
  let asym = @csr.Csr::new(2, 2, [0, 2, 3], [0, 1, 1], [2.0, 1.0, 2.0])
  assert_true(
    r6_is_err_lu(() => {
      let _ = @solve.minres(asym, [1.0, 1.0])
    }),
  )
  // ILU(0) and ILUT rejected by MINRES.
  let sym = @ops.identity(2, 2.0)
  assert_true(
    r6_is_err_lu(() => {
      let _ = @solve.minres(
        sym,
        [1.0, 1.0],
        precond=@solve.Precond::Ilu0(@solve.Ilu0Precond::new(sym)),
      )
    }),
  )
  assert_true(
    r6_is_err_lu(() => {
      let _ = @solve.minres(
        sym,
        [1.0, 1.0],
        precond=@solve.Precond::Ilut(@solve.IlutPrecond::new(sym)),
      )
    }),
  )
  // Negative Jacobi preconditioner rejected by MINRES (r^T M^-1 r < 0).
  let neg_j = @solve.Precond::Jacobi(
    @solve.JacobiPrecond::new(@ops.identity(2, -1.0)),
  )
  assert_true(
    r6_is_err_lu(() => {
      let _ = @solve.minres(sym, [1.0, 1.0], precond=neg_j)
    }),
  )
  // Zero RHS returns zero solution immediately.
  let mr0 = @solve.minres(sym, [0.0, 0.0])
  assert_true(mr0.converged)
  assert_eq(mr0.x, [0.0, 0.0])
  // Underdetermined 1x3 LSQR finds minimum-norm solution [1/3, 1/3, 1/3].
  let under = @csr.Csr::new(1, 3, [0, 3], [0, 1, 2], [1.0, 1.0, 1.0])
  let lsq = @solve.lsqr(under, [1.0])
  assert_true(lsq.converged)
  for v in lsq.x {
    assert_true(Double::abs(v - 1.0 / 3.0) < 1.0e-10)
  }
  // Negative damp rejected by LSQR.
  assert_true(
    r6_is_err_lu(() => {
      let _ = @solve.lsqr(under, [1.0], damp=-0.1)
    }),
  )
}

///|
test "r6 eigenvalue solvers reject invalid k, asymmetric, and non-finite inputs" {
  let asym = @csr.Csr::new(2, 2, [0, 2, 3], [0, 1, 1], [1.0, 2.0, 3.0])
  assert_true(
    r6_is_err_lu(() => {
      let _ = @eigen.lanczos(asym, 1)
    }),
  )
  assert_true(
    r6_is_err_lu(() => {
      let _ = @eigen.lanczos_shift_invert(asym, 0.5, 1)
    }),
  )
  let id2 = @ops.identity(2, 1.0)
  assert_true(
    r6_is_err_lu(() => {
      let _ = @eigen.lanczos(id2, 0)
    }),
  )
  assert_true(
    r6_is_err_lu(() => {
      let _ = @eigen.lanczos(id2, 3)
    }),
  )
  assert_true(
    r6_is_err_lu(() => {
      let _ = @eigen.arnoldi_eigen(id2, 0)
    }),
  )
  assert_true(
    r6_is_err_lu(() => {
      let _ = @eigen.lanczos_generalized(id2, @ops.identity(3, 1.0), 1)
    }),
  )
  // 1x1 Arnoldi returns exact eigenvalue and zero residual.
  let one = @ops.identity(1, -4.25)
  let ar1 = @eigen.arnoldi_eigen(one, 1)
  assert_eq(ar1.converged, 1)
  assert_true(Double::abs(ar1.values[0].re + 4.25) < 1.0e-13)
  assert_true(Double::abs(ar1.values[0].im) < 1.0e-13)
  // Generalized 1x1.
  let g1 = @eigen.lanczos_generalized(
    @ops.identity(1, 6.0),
    @ops.identity(1, 2.0),
    1,
  )
  assert_eq(g1.converged, 1)
  assert_true(Double::abs(g1.values[0] - 3.0) < 1.0e-13)
}
