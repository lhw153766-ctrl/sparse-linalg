// Round 6 panic-safety audit (extended): malformed parameters, degenerate
// matrices, zero-skip / fallback branches, and capacity guards across the
// v0.2.0/v0.3.0 modules (AMD, sparse LU, IC(0), ILUT, SSOR, MINRES, LSQR,
// Lanczos, generalized Lanczos, Arnoldi).

///|
fn r6p_rejected(f : () -> Unit raise @err.SparseError) -> Bool {
  try {
    f()
    false
  } catch {
    _ => true
  }
}

///|
test "r6p LU validation, zero-RHS skips, cancellation, and overflow guards" {
  let nan = 0.0 / 0.0
  let id2 = @ops.identity(2, 1.0)
  let f = @solve.LuFactor::new(id2)
  assert_true(f.l_nnz() >= 2)
  assert_true(f.u_nnz() >= 2)
  // Zero right-hand-side entry exercises the forward/backward skip paths.
  assert_eq(f.solve([0.0, 1.0]), [0.0, 1.0])
  assert_true(
    r6p_rejected(() => {
      let _ = f.solve([1.0])
    }),
  )
  assert_true(
    r6p_rejected(() => {
      let _ = f.solve([nan, 1.0])
    }),
  )
  assert_true(
    r6p_rejected(() => {
      let _ = f.solve_transpose([1.0])
    }),
  )
  assert_true(
    r6p_rejected(() => {
      let _ = f.solve_transpose([nan, 1.0])
    }),
  )
  let rect = @csr.Csr::new(2, 3, [0, 1, 2], [0, 1], [1.0, 1.0])
  assert_true(
    r6p_rejected(() => {
      let _ = @solve.LuFactor::new_with_amd(rect)
    }),
  )
  assert_true(
    r6p_rejected(() => {
      let _ = f.refactorize(rect)
    }),
  )
  // refactorize without cached ordering (None branch).
  let f2 = f.refactorize(@ops.identity(2, 2.5))
  assert_true(Double::abs(f2.solve([1.0, 1.0])[0] - 0.4) < 1.0e-14)
  // Solution overflow guard in solve and solve_transpose.
  let tiny = @solve.LuFactor::new(@ops.identity(1, 1.0e-300))
  assert_true(
    r6p_rejected(() => {
      let _ = tiny.solve([1.0e308])
    }),
  )
  assert_true(
    r6p_rejected(() => {
      let _ = tiny.solve_transpose([1.0e308])
    }),
  )
  // Cancellation in the sparse triangular solve (xj == 0 skip).
  let canc = @csr.Csr::new(3, 3, [0, 1, 3, 6], [0, 0, 1, 0, 1, 2], [
    1.0, 1.0, 1.0, 1.0, 1.0, 1.0,
  ])
  let cf = @solve.LuFactor::new(canc)
  let rhs = [1.0, 2.0, 3.0]
  let cx = cf.solve(rhs)
  assert_true(@solve.relative_residual(canc, cx, rhs) < 1.0e-10)
  // xj overflow during the sparse lower-triangular solve.
  let ov = @csr.Csr::new(3, 3, [0, 2, 5, 6], [0, 2, 0, 1, 2, 2], [
    1.0, -1.0e308, 1.0, 1.0, 1.0e308, 1.0,
  ])
  assert_true(
    r6p_rejected(() => {
      let _ = @solve.LuFactor::new(ov)
    }),
  )
  // Overflowing L multiplier with an allowed subnormal pivot_tol.
  let tiny_piv = 5.0e-324
  let tp = @csr.Csr::new(2, 2, [0, 1, 3], [0, 0, 1], [tiny_piv, 1.0, 1.0])
  assert_true(
    r6p_rejected(() => {
      let _ = @solve.LuFactor::new(tp, pivot_tol=tiny_piv)
    }),
  )
}

///|
test "r6p IC0, ILUT, and SSOR validation, empty factors, and apply guards" {
  let nan = 0.0 / 0.0
  let id2 = @ops.identity(2, 1.0)
  let empty = @csr.Csr::new(0, 0, [0], [], [])
  let rect = @csr.Csr::new(2, 3, [0, 1, 2], [0, 1], [1.0, 1.0])
  // IC(0).
  let ic_empty = @solve.Ic0Precond::new(empty)
  assert_eq(ic_empty.nnz(), 0)
  assert_eq(ic_empty.apply([]), [])
  assert_true(
    r6p_rejected(() => {
      let _ = @solve.Ic0Precond::new(rect)
    }),
  )
  assert_true(
    r6p_rejected(() => {
      let _ = @solve.Ic0Precond::new(id2, shift=-1.0)
    }),
  )
  assert_true(
    r6p_rejected(() => {
      let _ = @solve.Ic0Precond::new(@ops.identity(1, nan))
    }),
  )
  // Symmetric matrix with a missing diagonal entry: upper entry breaks scan.
  let nodiag = @csr.Csr::new(2, 2, [0, 1, 2], [1, 0], [1.0, 1.0])
  assert_true(
    r6p_rejected(() => {
      let _ = @solve.Ic0Precond::new(nodiag)
    }),
  )
  let ic = @solve.Ic0Precond::new(id2)
  assert_true(
    r6p_rejected(() => {
      let _ = ic.apply([1.0])
    }),
  )
  assert_true(
    r6p_rejected(() => {
      let _ = ic.apply([nan, 1.0])
    }),
  )
  let ic_tiny = @solve.Ic0Precond::new(@ops.identity(1, 1.0e-300))
  assert_true(
    r6p_rejected(() => {
      let _ = ic_tiny.apply([1.0e308])
    }),
  )
  // ILUT.
  let il_empty = @solve.IlutPrecond::new(empty)
  assert_eq(il_empty.nnz(), 0)
  assert_eq(il_empty.apply([]), [])
  assert_true(
    r6p_rejected(() => {
      let _ = @solve.IlutPrecond::new(rect)
    }),
  )
  assert_true(
    r6p_rejected(() => {
      let _ = @solve.IlutPrecond::new(@ops.identity(1, nan))
    }),
  )
  let zrow = @csr.Csr::new(2, 2, [0, 0, 2], [0, 1], [1.0, 1.0])
  assert_true(
    r6p_rejected(() => {
      let _ = @solve.IlutPrecond::new(zrow)
    }),
  )
  let zdiag = @csr.Csr::new(2, 2, [0, 1, 2], [1, 0], [1.0, 1.0])
  assert_true(
    r6p_rejected(() => {
      let _ = @solve.IlutPrecond::new(zdiag)
    }),
  )
  // Fill update cancels a pending heap entry to exactly zero (wk == 0 skip).
  let cancel_il = @csr.Csr::new(3, 3, [0, 2, 3, 6], [0, 1, 1, 0, 1, 2], [
    1.0, 1.0, 1.0, 1.0, 1.0, 1.0,
  ])
  let il = @solve.IlutPrecond::new(cancel_il, fill=10, drop_tol=1.0e-12)
  assert_true(il.nnz() >= 3)
  let il_tiny = @solve.IlutPrecond::new(@ops.identity(1, 1.0e-300))
  assert_true(
    r6p_rejected(() => {
      let _ = il_tiny.apply([1.0e308])
    }),
  )
  let z = il_tiny.apply([1.0e-300])
  assert_true(Double::abs(z[0] - 1.0) < 1.0e-12)
  // Subnormal diagonal after a huge multiplier overflows in factorization.
  let big_row = @csr.Csr::new(2, 2, [0, 1, 3], [0, 0, 1], [
    5.0e-324, 1.0e308, 1.0,
  ])
  assert_true(
    r6p_rejected(() => {
      let _ = @solve.IlutPrecond::new(big_row)
    }),
  )
  // SSOR.
  let ss_empty = @solve.SsorPrecond::new(empty)
  assert_eq(ss_empty.apply([]), [])
  assert_true(
    Double::abs(@solve.SsorPrecond::new(id2, omega=1.25).omega() - 1.25) <
    1.0e-15,
  )
  assert_true(
    r6p_rejected(() => {
      let _ = @solve.SsorPrecond::new(rect)
    }),
  )
  assert_true(
    r6p_rejected(() => {
      let _ = @solve.SsorPrecond::new(@ops.identity(1, nan))
    }),
  )
  assert_true(
    r6p_rejected(() => {
      let _ = @solve.SsorPrecond::new(@ops.identity(1, 5.0e-324))
    }),
  )
  let ss = @solve.SsorPrecond::new(id2)
  assert_true(
    r6p_rejected(() => {
      let _ = ss.apply([1.0])
    }),
  )
  assert_true(
    r6p_rejected(() => {
      let _ = ss.apply([nan, 1.0])
    }),
  )
  let ss_tiny = @solve.SsorPrecond::new(@ops.identity(1, 1.0e-300))
  assert_true(
    r6p_rejected(() => {
      let _ = ss_tiny.apply([1.0e308])
    }),
  )
}

///|
test "r6p MINRES and LSQR validation, warm starts, and breakdown guards" {
  let nan = 0.0 / 0.0
  let id2 = @ops.identity(2, 1.0)
  // MINRES subnormal scaling recursion path.
  let small_a = @ops.identity(2, 1.0e-150)
  let small_b = [1.0e-150, 2.0e-150]
  let mr_sub = @solve.minres(small_a, small_b)
  assert_true(mr_sub.converged)
  assert_true(Double::abs(mr_sub.x[0] - 1.0) < 1.0e-9)
  assert_true(Double::abs(mr_sub.x[1] - 2.0) < 1.0e-9)
  // Valid/invalid initial guesses.
  let mr_init = @solve.minres(id2, [3.0, 4.0], initial=Some([1.0, 2.0]))
  assert_true(mr_init.converged)
  assert_true(
    r6p_rejected(() => {
      let _ = @solve.minres(id2, [1.0, 1.0], initial=Some([1.0]))
    }),
  )
  assert_true(
    r6p_rejected(() => {
      let _ = @solve.minres(id2, [1.0, 1.0], initial=Some([nan, 1.0]))
    }),
  )
  // Empty system.
  let empty = @csr.Csr::new(0, 0, [0], [], [])
  let mr_empty = @solve.minres(empty, [])
  assert_true(mr_empty.converged)
  assert_eq(mr_empty.x, [])
  // Extremely large RHS: the scaling path either solves it accurately or
  // rejects it, but never returns a non-finite iterate.
  let big_b = [1.0e308, 1.0e308, 1.0e308, 1.0e308]
  let mr_big = Some(@solve.minres(@ops.identity(4, 1.0), big_b)) catch {
    _ => None
  }
  if mr_big is Some(r) {
    assert_true(@solve.is_finite_vector(r.x))
    assert_true(@solve.is_finite_val(r.residual))
  }
  // Exact initial guess evaluates true residual at iter 0.
  let mr_exact = @solve.minres(id2, [1.0, 2.0], initial=Some([1.0, 2.0]))
  assert_true(mr_exact.converged)
  assert_eq(mr_exact.iterations, 0)
  // Preconditioned residual vanishing from dot underflow.
  let tiny_b = [1.0e-200, 1.0e-200]
  assert_true(
    r6p_rejected(() => {
      let _ = @solve.minres(id2, tiny_b)
    }),
  )
  // Zero matrix breaks out at gamma == 0 without panicking.
  let z2 = @csr.Csr::new(2, 2, [0, 0, 0], [], [])
  let mr_zero = @solve.minres(z2, [1.0, 0.0])
  assert_true(!mr_zero.converged)
  assert_true(@solve.is_finite_vector(mr_zero.x))
  // LSQR validation and warm start.
  let rect = @csr.Csr::new(2, 3, [0, 1, 2], [0, 1], [1.0, 1.0])
  assert_true(
    r6p_rejected(() => {
      let _ = @solve.lsqr(rect, [1.0])
    }),
  )
  assert_true(
    r6p_rejected(() => {
      let _ = @solve.lsqr(id2, [nan, 1.0])
    }),
  )
  assert_true(
    r6p_rejected(() => {
      let _ = @solve.lsqr(id2, [1.0, 1.0], initial=Some([1.0]))
    }),
  )
  assert_true(
    r6p_rejected(() => {
      let _ = @solve.lsqr(id2, [1.0, 1.0], initial=Some([nan, 1.0]))
    }),
  )
  let lsq_init = @solve.lsqr(id2, [1.0, 2.0], initial=Some([1.0, 2.0]))
  assert_true(lsq_init.converged)
  assert_eq(lsq_init.residual, 0.0)
  // n == 0 and m == 0 rectangular cases.
  let m2n0 = @csr.Csr::new(2, 0, [0, 0, 0], [], [])
  let lsq_n0 = @solve.lsqr(m2n0, [1.0, 2.0])
  assert_true(!lsq_n0.converged)
  assert_true(@solve.is_finite_val(lsq_n0.residual))
  let lsq_n0z = @solve.lsqr(m2n0, [0.0, 0.0])
  assert_true(lsq_n0z.converged)
  let m0n2 = @csr.Csr::new(0, 2, [0], [], [])
  let lsq_m0 = @solve.lsqr(m0n2, [])
  assert_true(lsq_m0.converged)
  assert_eq(lsq_m0.x, [0.0, 0.0])
  // RHS norm overflow for LSQR.
  let id4 = @ops.identity(4, 1.0)
  assert_true(
    r6p_rejected(() => {
      let _ = @solve.lsqr(id4, big_b)
    }),
  )
  // Zero RHS returns zero with converged.
  let lsq_zero = @solve.lsqr(id2, [0.0, 0.0])
  assert_true(lsq_zero.converged)
  assert_eq(lsq_zero.x, [0.0, 0.0])
  // Damped problem with A^T b == 0 returns x = 0 via normal residual early exit.
  let col = @csr.Csr::new(2, 1, [0, 1, 1], [0], [1.0])
  let lsq_damped = @solve.lsqr(col, [0.0, 1.0], damp=1.0)
  assert_true(lsq_damped.converged)
  assert_true(Double::abs(lsq_damped.x[0]) < 1.0e-14)
  // Iterate overflow guard.
  let tiny_id = @ops.identity(1, 1.0e-300)
  assert_true(
    r6p_rejected(() => {
      let _ = @solve.lsqr(tiny_id, [1.0e308])
    }),
  )
  // Non-converged budget path through final true-residual evaluation.
  let dense3 = @csr.Csr::new(3, 3, [0, 3, 6, 9], [0, 1, 2, 0, 1, 2, 0, 1, 2], [
    2.0, 1.0, 0.0, 1.0, 3.0, 1.0, 0.0, 1.0, 4.0,
  ])
  let lsq_budget = @solve.lsqr(
    dense3,
    [1.0, 1.0, 1.0],
    options=@solve.SolverOptions::new(1.0e-30, 1),
  )
  assert_true(!lsq_budget.converged)
  assert_true(@solve.is_finite_vector(lsq_budget.x))
  assert_true(@solve.is_finite_val(lsq_budget.residual))
}

///|
test "r6p eigen solver validation, fallbacks, and capacity guards" {
  let nan = 0.0 / 0.0
  let id2 = @ops.identity(2, 1.0)
  let id3 = @ops.identity(3, 1.0)
  let rect = @csr.Csr::new(2, 3, [0, 1, 2], [0, 1], [1.0, 1.0])
  let rect_m = @csr.Csr::new(3, 2, [0, 1, 2, 3], [0, 1, 0], [1.0, 1.0, 1.0])
  let asym2 = @csr.Csr::new(2, 2, [0, 2, 3], [0, 1, 1], [2.0, 1.0, 2.0])
  let nan_i = @ops.identity(1, nan)
  // Lanczos validation.
  assert_true(
    r6p_rejected(() => {
      let _ = @eigen.lanczos(rect, 1)
    }),
  )
  assert_true(
    r6p_rejected(() => {
      let _ = @eigen.lanczos(id2, 2, max_iter=1)
    }),
  )
  assert_true(
    r6p_rejected(() => {
      let _ = @eigen.lanczos(id2, 1, tol=0.0)
    }),
  )
  assert_true(
    r6p_rejected(() => {
      let _ = @eigen.lanczos(nan_i, 1)
    }),
  )
  assert_true(
    r6p_rejected(() => {
      let _ = @eigen.lanczos(asym2, 1)
    }),
  )
  // Shift-invert Lanczos validation.
  assert_true(
    r6p_rejected(() => {
      let _ = @eigen.lanczos_shift_invert(rect, 0.5, 1)
    }),
  )
  assert_true(
    r6p_rejected(() => {
      let _ = @eigen.lanczos_shift_invert(id2, 0.5, 3)
    }),
  )
  assert_true(
    r6p_rejected(() => {
      let _ = @eigen.lanczos_shift_invert(id2, 0.5, 2, max_iter=1)
    }),
  )
  assert_true(
    r6p_rejected(() => {
      let _ = @eigen.lanczos_shift_invert(id2, nan, 1)
    }),
  )
  assert_true(
    r6p_rejected(() => {
      let _ = @eigen.lanczos_shift_invert(id2, 0.5, 1, tol=0.0)
    }),
  )
  assert_true(
    r6p_rejected(() => {
      let _ = @eigen.lanczos_shift_invert(nan_i, 0.5, 1)
    }),
  )
  assert_true(
    r6p_rejected(() => {
      let _ = @eigen.lanczos_shift_invert(asym2, 0.5, 1)
    }),
  )
  // Power iteration validation, zero matrix, and non-converged scale path.
  assert_true(
    r6p_rejected(() => {
      let _ = @eigen.power_iteration(rect)
    }),
  )
  let empty = @csr.Csr::new(0, 0, [0], [], [])
  assert_true(
    r6p_rejected(() => {
      let _ = @eigen.power_iteration(empty)
    }),
  )
  assert_true(
    r6p_rejected(() => {
      let _ = @eigen.power_iteration(id2, max_iter=0)
    }),
  )
  assert_true(
    r6p_rejected(() => {
      let _ = @eigen.power_iteration(id2, tol=0.0)
    }),
  )
  assert_true(
    r6p_rejected(() => {
      let _ = @eigen.power_iteration(nan_i)
    }),
  )
  let z2 = @csr.Csr::new(2, 2, [0, 0, 0], [], [])
  let (lz, vz, rz, cz) = @eigen.power_iteration(z2)
  assert_eq(lz, 0.0)
  assert_true(cz)
  assert_eq(rz, 0.0)
  assert_true(@solve.is_finite_vector(vz))
  let slow = @csr.Csr::new(2, 2, [0, 1, 2], [0, 1], [0.9, 0.8])
  let (ls, vs, _rs, cs) = @eigen.power_iteration(slow, max_iter=1, tol=1.0e-300)
  assert_true(!cs)
  assert_true(@solve.is_finite_val(ls))
  assert_true(@solve.is_finite_vector(vs))
  // Power iteration overflow path (some seeds produce a same-sign initial
  // vector whose row sum overflows).
  let dense4 = @ops.from_dense(Array::make(16, 1.0e308), 4, 4, _ => true)
  let mut overflow_seen = false
  for seed in 1..<=40 {
    try {
      let _ = @eigen.power_iteration(dense4, max_iter=1, seed~)
    } catch {
      @err.SparseError::UnsupportedMatrix(_) => overflow_seen = true
      _ => ()
    }
  }
  assert_true(overflow_seen)
  // Generalized validation.
  assert_true(
    r6p_rejected(() => {
      let _ = @eigen.lanczos_generalized(rect, id2, 1)
    }),
  )
  assert_true(
    r6p_rejected(() => {
      let _ = @eigen.lanczos_generalized(id2, rect_m, 1)
    }),
  )
  assert_true(
    r6p_rejected(() => {
      let _ = @eigen.lanczos_generalized(id2, id3, 1)
    }),
  )
  assert_true(
    r6p_rejected(() => {
      let _ = @eigen.lanczos_generalized(id2, id2, 2, max_iter=1)
    }),
  )
  assert_true(
    r6p_rejected(() => {
      let _ = @eigen.lanczos_generalized(id2, id2, 1, tol=0.0)
    }),
  )
  assert_true(
    r6p_rejected(() => {
      let _ = @eigen.lanczos_generalized(nan_i, @ops.identity(1, 1.0), 1)
    }),
  )
  assert_true(
    r6p_rejected(() => {
      let _ = @eigen.lanczos_generalized(asym2, id2, 1)
    }),
  )
  assert_true(
    r6p_rejected(() => {
      let _ = @eigen.lanczos_generalized(id2, asym2, 1)
    }),
  )
  assert_true(
    r6p_rejected(() => {
      let _ = @eigen.lanczos_generalized_shift_invert(id2, id2, nan, 1)
    }),
  )
  let neg2 = @ops.identity(2, -1.0)
  assert_true(
    r6p_rejected(() => {
      let _ = @eigen.lanczos_generalized(id2, neg2, 1)
    }),
  )
  assert_true(
    r6p_rejected(() => {
      let _ = @eigen.lanczos_generalized_shift_invert(id2, neg2, 0.0, 1)
    }),
  )
  // Tiny M forces the canonical-basis fallback in make_m_unit and the
  // |eval| <= 1 branch of the scale selection.
  let tiny_m = @ops.identity(2, 1.0e-300)
  let tiny_res = @eigen.lanczos_generalized_shift_invert(
    id2,
    tiny_m,
    0.0,
    1,
    max_iter=4,
    tol=1.0e-8,
  )
  assert_eq(tiny_res.values.length(), 1)
  assert_true(@solve.is_finite_val(tiny_res.values[0]))
  // Identity pencil exercises the beta == 0 restart and fresh M-unit vector.
  let restart_res = @eigen.lanczos_generalized_shift_invert(
    id2,
    id2,
    0.0,
    1,
    max_iter=4,
    tol=1.0e-10,
  )
  assert_eq(restart_res.values.length(), 1)
  assert_true(Double::abs(restart_res.values[0] - 1.0) < 1.0e-8)
  // Arnoldi validation and m_cap selection branches.
  assert_true(
    r6p_rejected(() => {
      let _ = @eigen.arnoldi_eigen(rect, 1)
    }),
  )
  assert_true(
    r6p_rejected(() => {
      let _ = @eigen.arnoldi_eigen(id2, 1, tol=0.0)
    }),
  )
  assert_true(
    r6p_rejected(() => {
      let _ = @eigen.arnoldi_eigen(nan_i, 1)
    }),
  )
  let ar_small_m = @eigen.arnoldi_eigen(id3, 2, krylov_dim=1)
  assert_true(ar_small_m.values.length() == 2)
  let ar_mid_m = @eigen.arnoldi_eigen(@ops.identity(5, 1.0), 1, krylov_dim=2)
  assert_true(ar_mid_m.values.length() == 1)
  assert_true(Double::abs(ar_mid_m.values[0].re - 1.0) < 1.0e-8)
  // ComplexEigen::abs.
  let ce : @eigen.ComplexEigen = { re: 3.0, im: 4.0, }
  assert_eq(ce.abs(), 5.0)
  // Capacity guards reject oversized dimensions before touching the pattern.
  let huge : @csr.Csr[Double] = @csr.Csr::new_unchecked(
    1_000_001,
    1_000_001,
    [0],
    [],
    [],
  )
  assert_true(
    r6p_rejected(() => {
      let _ = @solve.Ic0Precond::new(huge)
    }),
  )
  assert_true(
    r6p_rejected(() => {
      let _ = @solve.SsorPrecond::new(huge)
    }),
  )
  assert_true(
    r6p_rejected(() => {
      let _ = @solve.LuFactor::new(huge)
    }),
  )
  assert_true(
    r6p_rejected(() => {
      let _ = @solve.LuFactor::new_with_amd(huge)
    }),
  )
  assert_true(
    r6p_rejected(() => {
      let _ = @solve.IlutPrecond::new(huge)
    }),
  )
  assert_true(
    r6p_rejected(() => {
      let _ = @solve.minres(huge, [])
    }),
  )
  assert_true(
    r6p_rejected(() => {
      let _ = @solve.lsqr(huge, [])
    }),
  )
  assert_true(
    r6p_rejected(() => {
      let _ = @reorder.approximate_minimum_degree(huge)
    }),
  )
  assert_true(
    r6p_rejected(() => {
      let _ = @eigen.lanczos(huge, 1)
    }),
  )
  assert_true(
    r6p_rejected(() => {
      let _ = @eigen.lanczos_shift_invert(huge, 0.0, 1)
    }),
  )
  assert_true(
    r6p_rejected(() => {
      let _ = @eigen.power_iteration(huge)
    }),
  )
  assert_true(
    r6p_rejected(() => {
      let _ = @eigen.lanczos_generalized(huge, huge, 1)
    }),
  )
  assert_true(
    r6p_rejected(() => {
      let _ = @eigen.lanczos_generalized_shift_invert(huge, huge, 0.0, 1)
    }),
  )
  assert_true(
    r6p_rejected(() => {
      let _ = @eigen.arnoldi_eigen(huge, 1)
    }),
  )
  // Workspace capacity guards with valid empty/diagonal 6000x6000 patterns.
  let n = 6000
  let empty6000 = @csr.Csr::new(n, n, Array::make(n + 1, 0), [], [])
  assert_true(
    r6p_rejected(() => {
      let _ = @eigen.lanczos(empty6000, 1, max_iter=n)
    }),
  )
  assert_true(
    r6p_rejected(() => {
      let _ = @eigen.arnoldi_eigen(empty6000, 1, krylov_dim=n)
    }),
  )
  let diag_rp : Array[Int32] = Array::makei(n + 1, i => i)
  let diag_ci : Array[Int32] = Array::makei(n, i => i)
  let diag_v : Array[Double] = Array::make(n, 1.0)
  let diag6000 = @csr.Csr::new(n, n, diag_rp, diag_ci, diag_v)
  assert_true(
    r6p_rejected(() => {
      let _ = @eigen.lanczos_generalized(diag6000, diag6000, 1, max_iter=n)
    }),
  )
}
