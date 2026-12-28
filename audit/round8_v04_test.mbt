// Round 8 adversarial audit for v0.4.0 features:
// LuFactor::solve_refined, LdltFactor, and tfqmr.

///|
fn r8_rejected(f : () -> Unit raise @err.SparseError) -> Bool {
  try {
    f()
    false
  } catch {
    _ => true
  }
}

///|
fn r8_pascal(n : Int32) -> @csr.Csr[Double] raise @err.SparseError {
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
fn r8_tridiag(
  n : Int32,
  diag : Double,
  lower : Double,
  upper : Double,
) -> @csr.Csr[Double] raise @err.SparseError {
  let coo : @coo.Coo[Double] = @coo.Coo::empty(n, n)
  for i = 0; i < n; i = i + 1 {
    if i > 0 {
      coo.push(i, i - 1, lower)
    }
    coo.push(i, i, diag)
    if i + 1 < n {
      coo.push(i, i + 1, upper)
    }
  }
  coo.to_csr()
}

///|
test "r8 solve_refined handles 0x0, exact, mismatch, overflow, and ill-conditioned systems" {
  // 0x0 factor and system.
  let empty : @csr.Csr[Double] = @csr.Csr::new(0, 0, [0], [], [])
  let fe = @solve.LuFactor::new(empty)
  let (xe, re) = fe.solve_refined(empty, [], max_steps=2)
  assert_eq(xe.length(), 0)
  assert_eq(re, 0.0)
  // Validation: max_steps, tol, matrix dimension, rhs dimension, non-finite.
  let a2 = @ops.identity(2, 2.0)
  let f2 = @solve.LuFactor::new(a2)
  assert_true(
    r8_rejected(() => {
      let _ = f2.solve_refined(a2, [2.0, 2.0], max_steps=-1)
    }),
  )
  assert_true(
    r8_rejected(() => {
      let _ = f2.solve_refined(a2, [2.0, 2.0], tol=0.0)
    }),
  )
  assert_true(
    r8_rejected(() => {
      let _ = f2.solve_refined(a2, [2.0, 2.0], tol=-1.0)
    }),
  )
  assert_true(
    r8_rejected(() => {
      let _ = f2.solve_refined(a2, [2.0, 2.0], tol=0.0 / 0.0)
    }),
  )
  assert_true(
    r8_rejected(() => {
      let _ = f2.solve_refined(a2, [2.0, 2.0], tol=1.0 / 0.0)
    }),
  )
  let a3 = @ops.identity(3, 2.0)
  assert_true(
    r8_rejected(() => {
      let _ = f2.solve_refined(a3, [1.0, 1.0, 1.0])
    }),
  )
  assert_true(
    r8_rejected(() => {
      let _ = f2.solve_refined(a2, [1.0])
    }),
  )
  assert_true(
    r8_rejected(() => {
      let _ = f2.solve_refined(a2, [0.0 / 0.0, 1.0])
    }),
  )
  // Exact identity solve returns immediately with zero residual.
  let b2 = [4.0, -6.0]
  let (x_exact, r_exact) = f2.solve_refined(a2, b2, max_steps=3)
  assert_true(Double::abs(x_exact[0] - 2.0) < 1.0e-15)
  assert_true(Double::abs(x_exact[1] + 3.0) < 1.0e-15)
  assert_true(r_exact <= 1.0e-15)
  // Passing a different matrix makes the candidate residual not strictly
  // smaller, so the update is rejected.
  let a_diff = @csr.Csr::new(2, 2, [0, 2, 4], [0, 1, 0, 1], [1.0, 0.0, 0.0, 2.0])
  let f_id = @solve.LuFactor::new(@ops.identity(2, 1.0))
  let (x_rej, r_rej) = f_id.solve_refined(a_diff, [1.0, 1.0], max_steps=3)
  assert_true(Double::abs(x_rej[0] - 1.0) < 1.0e-14)
  assert_true(Double::abs(x_rej[1] - 1.0) < 1.0e-14)
  assert_true(
    r8_rejected(() => {
      let _ = f2.solve_refined(a2, [2.0, 2.0], tol=0.0 / 0.0)
    }) &&
    @solve.is_finite_val(r_rej),
  )
  // Candidate addition overflow exercise: x = 1e308, correction = 1e308.
  let a_neg : @csr.Csr[Double] = @csr.Csr::new(1, 1, [0, 1], [0], [-1.0e-250])
  let f_one = @solve.LuFactor::new(@ops.identity(1, 1.0))
  let (x_ov, r_ov) = f_one.solve_refined(a_neg, [1.0e308], max_steps=1)
  assert_true(@solve.is_finite_vector(x_ov))
  assert_true(@solve.is_finite_val(r_ov))
  // Ill-conditioned Pascal system still improves over a single solve.
  let n = 7
  let pascal = r8_pascal(n)
  let xt : Array[Double] = Array::make(n, 1.0)
  let bp = pascal.spmv(xt)
  let fp = @solve.LuFactor::new(pascal)
  let x0 = fp.solve(bp)
  let r0 = @solve.relative_residual(pascal, x0, bp)
  let (xr, rr) = fp.solve_refined(pascal, bp, max_steps=3)
  assert_true(rr < r0)
  let mut e0 = 0.0
  let mut e1 = 0.0
  for i = 0; i < n; i = i + 1 {
    let d0 = Double::abs(x0[i] - 1.0)
    let d1 = Double::abs(xr[i] - 1.0)
    if d0 > e0 {
      e0 = d0
    }
    if d1 > e1 {
      e1 = d1
    }
  }
  assert_true(e1 < e0)
}

///|
test "r8 LdltFactor handles 0x0/1x1, half-stored, pivots, extreme scales, and overflows" {
  // 0x0.
  let empty : @csr.Csr[Double] = @csr.Csr::new(0, 0, [0], [], [])
  let fe = @solve.LdltFactor::new(empty)
  assert_eq(fe.n(), 0)
  assert_eq(fe.nnz(), 0)
  debug_inspect(fe.inertia(), content="(0, 0, 0)")
  debug_inspect(fe.log_abs_determinant(), content="(0, 1)")
  assert_eq(fe.solve_multi([[]]).length(), 1)
  // 1x1 positive and negative.
  let pos1 : @csr.Csr[Double] = @csr.Csr::new(1, 1, [0, 1], [0], [4.0])
  let fpos = @solve.LdltFactor::new_checked(pos1)
  assert_true(Double::abs(fpos.solve([8.0])[0] - 2.0) < 1.0e-15)
  let (p1, n1, z1) = fpos.inertia()
  assert_true(p1 == 1 && n1 == 0 && z1 == 0)
  let (ldp, sgp) = fpos.log_abs_determinant()
  assert_true(sgp == 1 && Double::abs(ldp - @math.ln(4.0)) < 1.0e-14)
  assert_eq(fpos.nnz(), 2)
  let neg1 : @csr.Csr[Double] = @csr.Csr::new(1, 1, [0, 1], [0], [-4.0])
  let fneg = @solve.LdltFactor::new(neg1)
  assert_true(Double::abs(fneg.solve([-8.0])[0] - 2.0) < 1.0e-15)
  let (p2, n2, z2) = fneg.inertia()
  assert_true(p2 == 0 && n2 == 1 && z2 == 0)
  let (ldn, sgn) = fneg.log_abs_determinant()
  assert_true(sgn == -1 && Double::abs(ldn - @math.ln(4.0)) < 1.0e-14)
  // Lower-triangle-only half-stored matrix exercises the symmetric fallback.
  let lower_only = @csr.Csr::new(2, 2, [0, 1, 3], [0, 0, 1], [2.0, 1.0, -3.0])
  let fl = @solve.LdltFactor::new(lower_only)
  let xl = fl.solve([2.5, 3.0])
  assert_true(Double::abs(xl[0] - 1.5) < 1.0e-13)
  assert_true(Double::abs(xl[1] + 0.5) < 1.0e-13)
  assert_true(
    r8_rejected(() => {
      let _ = @solve.LdltFactor::new_checked(lower_only)
    }),
  )
  // Symmetric full matrix accepted by new_checked; asymmetric rejected.
  let sym = @csr.Csr::new(2, 2, [0, 2, 4], [0, 1, 0, 1], [2.0, 1.0, 1.0, -3.0])
  let fsym = @solve.LdltFactor::new_checked(sym)
  assert_true(@solve.is_finite_vector(fsym.solve([1.0, 2.0])))
  let asym = @csr.Csr::new(2, 2, [0, 2, 4], [0, 1, 0, 1], [2.0, 1.0, 2.0, -3.0])
  assert_true(
    r8_rejected(() => {
      let _ = @solve.LdltFactor::new_checked(asym)
    }),
  )
  // Non-square, non-finite, over-limit dimension, and zero pivots.
  assert_true(
    r8_rejected(() => {
      let _ = @solve.LdltFactor::new(
        @csr.Csr::new(2, 3, [0, 1, 2], [0, 0], [1.0, 1.0]),
      )
    }),
  )
  assert_true(
    r8_rejected(() => {
      let _ = @solve.LdltFactor::new(
        @csr.Csr::new(1, 1, [0, 1], [0], [1.0 / 0.0]),
      )
    }),
  )
  let over = @csr.Csr::new_unchecked(
    @err.MAX_SPARSE_DIMENSION + 1,
    @err.MAX_SPARSE_DIMENSION + 1,
    [],
    [],
    [],
  )
  assert_true(
    r8_rejected(() => {
      let _ = @solve.LdltFactor::new(over)
    }),
  )
  let zero_pivot = @csr.Csr::new(2, 2, [0, 1, 2], [1, 0], [1.0, 1.0])
  assert_true(
    r8_rejected(() => {
      let _ = @solve.LdltFactor::new(zero_pivot)
    }),
  )
  let singular = @csr.Csr::new(2, 2, [0, 2, 4], [0, 1, 0, 1], [
    1.0, 1.0, 1.0, 1.0,
  ])
  assert_true(
    r8_rejected(() => {
      let _ = @solve.LdltFactor::new(singular)
    }),
  )
  // Extreme 1e-250 and 1e+250 scales remain solvable.
  let small = r8_tridiag(4, 4.0e-250, -1.0e-250, -1.0e-250)
  let fsmall = @solve.LdltFactor::new(small)
  let xs = fsmall.solve([1.0e-250, 1.0e-250, 1.0e-250, 1.0e-250])
  assert_true(xs[0] > 0.0 && @solve.is_finite_vector(xs))
  let large = r8_tridiag(4, 4.0e250, -1.0e250, -1.0e250)
  let flarge = @solve.LdltFactor::new(large)
  let xbig = flarge.solve([1.0e250, 1.0e250, 1.0e250, 1.0e250])
  assert_true(xbig[0] > 0.0 && @solve.is_finite_vector(xbig))
  // Overflow inside multipliers and Schur complement is reported cleanly.
  let tiny_pivot_huge_off = @csr.Csr::new(2, 2, [0, 2, 4], [0, 1, 0, 1], [
    1.0e-300, 1.0e150, 1.0e150, 1.0e-300,
  ])
  assert_true(
    r8_rejected(() => {
      let _ = @solve.LdltFactor::new(tiny_pivot_huge_off)
    }),
  )
  let huge_off = @csr.Csr::new(2, 2, [0, 2, 4], [0, 1, 0, 1], [
    1.0, 1.0e308, 1.0e308, 1.0,
  ])
  assert_true(
    r8_rejected(() => {
      let _ = @solve.LdltFactor::new(huge_off)
    }),
  )
  // Solve overflow and input validation.
  let tiny_diag : @csr.Csr[Double] = @csr.Csr::new(1, 1, [0, 1], [0], [1.0e-300])
  let ftd = @solve.LdltFactor::new(tiny_diag)
  assert_true(
    r8_rejected(() => {
      let _ = ftd.solve([1.0e300])
    }),
  )
  assert_true(
    r8_rejected(() => {
      let _ = fsym.solve([1.0])
    }),
  )
  assert_true(
    r8_rejected(() => {
      let _ = fsym.solve([0.0 / 0.0, 1.0])
    }),
  )
  let xs_multi = fsym.solve_multi([[1.0, 2.0], [3.0, -1.0]])
  assert_eq(xs_multi.length(), 2)
  assert_true(@solve.is_finite_vector(xs_multi[1]))
}

///|
test "r8 tfqmr validates inputs, all preconditioners, scales, and breakdowns" {
  // Input validation.
  let id2 = @ops.identity(2, 1.0)
  assert_true(
    r8_rejected(() => {
      let _ = @solve.tfqmr(id2, [1.0])
    }),
  )
  assert_true(
    r8_rejected(() => {
      let _ = @solve.tfqmr(@csr.Csr::new(2, 3, [0, 1, 2], [0, 0], [1.0, 1.0]), [
        1.0, 1.0,
      ])
    }),
  )
  assert_true(
    r8_rejected(() => {
      let _ = @solve.tfqmr(id2, [1.0, 0.0 / 0.0])
    }),
  )
  assert_true(
    r8_rejected(() => {
      let _ = @solve.tfqmr(@csr.Csr::new(1, 1, [0, 1], [0], [1.0 / 0.0]), [1.0])
    }),
  )
  assert_true(
    r8_rejected(() => {
      let _ = @solve.tfqmr(
        id2,
        [1.0, 1.0],
        options=@solve.SolverOptions::new(0.0, 10),
      )
    }),
  )
  assert_true(
    r8_rejected(() => {
      let _ = @solve.tfqmr(
        id2,
        [1.0, 1.0],
        options=@solve.SolverOptions::new(1.0e-10, 0),
      )
    }),
  )
  assert_true(
    r8_rejected(() => {
      let _ = @solve.tfqmr(id2, [1.0, 1.0], initial=Some([1.0]))
    }),
  )
  assert_true(
    r8_rejected(() => {
      let _ = @solve.tfqmr(id2, [1.0, 1.0], initial=Some([0.0 / 0.0, 0.0]))
    }),
  )
  // 0x0 system and zero rhs.
  let empty : @csr.Csr[Double] = @csr.Csr::new(0, 0, [0], [], [])
  let re = @solve.tfqmr(empty, [])
  assert_true(re.converged && re.iterations == 0)
  let rz = @solve.tfqmr(id2, [0.0, 0.0])
  assert_true(rz.converged && rz.residual == 0.0)
  // Budget exhaustion and zero-matrix breakdown.
  let opts_tight = @solve.SolverOptions::new(1.0e-14, 1)
  let rshort = @solve.tfqmr(
    r8_tridiag(8, 4.0, -1.5, -0.5),
    Array::make(8, 1.0),
    options=opts_tight,
  )
  assert_true(!rshort.converged)
  assert_true(rshort.iterations == 1)
  assert_true(@solve.is_finite_val(rshort.residual))
  let zero = @csr.Csr::new(3, 3, [0, 0, 0, 0], [], [])
  assert_true(
    r8_rejected(() => {
      let _ = @solve.tfqmr(zero, [1.0, 2.0, 3.0])
    }),
  )
  // All six preconditioner variants on compatible systems.
  let adv = r8_tridiag(16, 4.0, -1.5, -0.5)
  let x_true : Array[Double] = Array::make(16, 1.0)
  let b = adv.spmv(x_true)
  let opts = @solve.SolverOptions::new(1.0e-10, 1000)
  let general_preconds : Array[@solve.Precond] = [
    @solve.Precond::Identity,
    @solve.Precond::Jacobi(@solve.JacobiPrecond::new(adv)),
    @solve.Precond::Ilu0(@solve.Ilu0Precond::new(adv)),
    @solve.Precond::Ilut(@solve.IlutPrecond::new(adv)),
  ]
  for p in general_preconds {
    let r = @solve.tfqmr(adv, b, options=opts, precond=p)
    assert_true(r.converged)
    assert_true(@solve.relative_residual(adv, r.x, b) <= 1.0e-10)
  }
  let spd = r8_tridiag(12, 4.0, -1.0, -1.0)
  let bs = spd.spmv(x_true[:12].to_owned())
  let sym_preconds : Array[@solve.Precond] = [
    @solve.Precond::Ic0(@solve.Ic0Precond::new(spd)),
    @solve.Precond::Ssor(@solve.SsorPrecond::new(spd, omega=1.3)),
  ]
  for p in sym_preconds {
    let r = @solve.tfqmr(spd, bs, options=opts, precond=p)
    assert_true(r.converged)
    assert_true(@solve.relative_residual(spd, r.x, bs) <= 1.0e-10)
  }
  // Smallest positive subnormal 5e-324 system.
  let sub = 5.0e-324
  let sub_mat : @csr.Csr[Double] = @csr.Csr::new(1, 1, [0, 1], [0], [sub])
  let rsub = @solve.tfqmr(sub_mat, [sub], options=opts)
  assert_true(rsub.converged)
  assert_true(Double::abs(rsub.x[0] - 1.0) < 1.0e-8)
  // Huge matrix with small rhs: power-of-two down-scaling plus rhs scaling.
  let big_diag = @ops.identity(2, 1.0e200)
  let rbig = @solve.tfqmr(big_diag, [1.0, 1.0], options=opts)
  assert_true(rbig.converged)
  assert_true(@solve.is_finite_vector(rbig.x))
  assert_true(Double::abs(rbig.x[0] * 1.0e200 - 1.0) < 1.0e-8)
  // Tiny rhs triggers right-hand-side power-of-two normalization.
  let tiny_b = [1.0e-250, -2.0e-250]
  let rtb = @solve.tfqmr(id2, tiny_b, options=opts)
  assert_true(rtb.converged)
  assert_true(Double::abs(rtb.x[0] - 1.0e-250) < 1.0e-258)
  // RHS scaling with warm starts: wrong length, non-finite, and valid.
  assert_true(
    r8_rejected(() => {
      let _ = @solve.tfqmr(id2, tiny_b, options=opts, initial=Some([1.0]))
    }),
  )
  assert_true(
    r8_rejected(() => {
      let _ = @solve.tfqmr(
        id2,
        tiny_b,
        options=opts,
        initial=Some([0.0 / 0.0, 0.0]),
      )
    }),
  )
  let rtinit = @solve.tfqmr(id2, tiny_b, options=opts, initial=Some([0.0, 0.0]))
  assert_true(rtinit.converged)
  // Rescaled solution overflow path.
  let tiny_a = @ops.identity(1, 1.0e-250)
  assert_true(
    r8_rejected(() => {
      let _ = @solve.tfqmr(
        tiny_a,
        [1.0e80],
        options=@solve.SolverOptions::new(1.0e-10, 50),
      )
    }),
  )
  // Breakdown branches: non-finite tau, zero tau, non-finite rho, zero rho,
  // non-finite (r0*, v), and non-finite alpha.
  let a_big = @csr.Csr::new(1, 1, [0, 1], [0], [1.0e99])
  assert_true(
    r8_rejected(() => {
      let _ = @solve.tfqmr(a_big, [1.0], options=opts, initial=Some([1.0e250]))
    }),
  )
  let round_mat = @csr.Csr::new(2, 2, [0, 2, 4], [0, 1, 0, 1], [
    0.1, 0.2, 0.2, 0.4,
  ])
  let ones2 = [1.0, 1.0]
  let b_round = round_mat.spmv(ones2)
  assert_true(
    r8_rejected(() => {
      let _ = @solve.tfqmr(
        round_mat,
        b_round,
        options=@solve.SolverOptions::new(1.0e-300, 2),
        initial=Some(ones2),
      )
    }),
  )
  assert_true(
    r8_rejected(() => {
      let _ = @solve.tfqmr(a_big, [1.0], options=opts, initial=Some([1.0e200]))
    }),
  )
  let tiny_rhs = [1.0, 1.0e-200]
  assert_true(
    r8_rejected(() => {
      let _ = @solve.tfqmr(
        id2,
        tiny_rhs,
        options=@solve.SolverOptions::new(1.0e-300, 2),
        initial=Some([1.0, 0.0]),
      )
    }),
  )
  let huge_blend = @csr.Csr::new(3, 3, [0, 2, 3, 4], [0, 1, 1, 2], [
    1.0e308, 1.0e308, 1.0e308, 1.0e-300,
  ])
  assert_true(
    r8_rejected(() => {
      let _ = @solve.tfqmr(huge_blend, [1.0, 1.0, 1.0], options=opts)
    }),
  )
  let alpha_overflow : @csr.Csr[Double] = @csr.Csr::new(1, 1, [0, 1], [0], [
    1.0e-320,
  ])
  assert_true(
    r8_rejected(() => {
      let _ = @solve.tfqmr(alpha_overflow, [1.0], options=opts)
    }),
  )
}

///|
fn r8_tfqmr_raises_extreme(
  n : Int32,
  dense : Array[Double],
  b : Array[Double],
  initial : Array[Double]?,
  tol : Double,
) -> Bool {
  try {
    let a = @ops.from_dense(dense, n, n, x => x != 0.0)
    let _ = @solve.tfqmr(
      a,
      b,
      options=@solve.SolverOptions::new(tol, 8),
      initial~,
    )
    false
  } catch {
    _ => true
  }
}

///|
test "r8 tfqmr extreme-scale breakdown branches return SparseError" {
  // Deterministic pathological systems exercising overflow/breakdown guards
  // in direction, residual, preconditioned, and recurrence updates.
  assert_true(
    r8_tfqmr_raises_extreme(
      2,
      [1.0e100, 1.0e100, 1.0e-250, 1.0e100],
      [-1.0, 0.1],
      Some([-1.0e-300, -1.0e-100]),
      1.0e-300,
    ),
  )
  assert_true(
    r8_tfqmr_raises_extreme(
      2,
      [1.0, -1.0e250, 1.0e-200, -1.0e-300],
      [1.0e-200, -1.0],
      None,
      1.0e-12,
    ),
  )
  assert_true(
    r8_tfqmr_raises_extreme(
      3,
      [-0.1, 5.0e-324, -1.0, -1.0e100, 3.0, 1.0e-250, -0.1, 1.0e-250, -1.0e250],
      [1.0e100, -1.0e305, -1.0e100],
      Some([1.0e-200, -1.0e305, 1.0]),
      1.0e-12,
    ),
  )
  assert_true(
    r8_tfqmr_raises_extreme(
      3,
      [
        -2.0, 1.0e-300, 1.0e-100, -2.0, -1.0e-250, -1.0e-100, -1.0e-300, -0.1, -1.0e-250,
      ],
      [1.0e-300, 1.0e-300, 1.0e-100],
      None,
      1.0e-12,
    ),
  )
  assert_true(
    r8_tfqmr_raises_extreme(
      3,
      [
        1.0e250, -1.0e250, -1.0e250, -1.0e305, 1.0, -0.1, 1.0e200, 1.0e-100, 5.0e-324,
      ],
      [1.0e-200, 5.0e-324, 1.0],
      None,
      1.0e-12,
    ),
  )
  assert_true(
    r8_tfqmr_raises_extreme(
      2,
      [-2.0, -2.0, -1.0e-100, -2.0],
      [1.0e-300, 3.0],
      None,
      1.0e-300,
    ),
  )
  assert_true(
    r8_tfqmr_raises_extreme(
      2,
      [-1.0e100, 0.0, -1.0e250, -1.0e100],
      [-1.0e305, -1.0e100],
      None,
      1.0e-12,
    ),
  )
  assert_true(
    r8_tfqmr_raises_extreme(
      3,
      [1.0e-300, 1.0e100, 3.0, -1.0e-100, 1.0, -0.1, 1.0, 1.0, 1.0e-100],
      [-1.0e100, 1.0, 0.0],
      None,
      1.0e-12,
    ),
  )
  assert_true(
    r8_tfqmr_raises_extreme(
      2,
      [-1.0e-300, 5.0e-324, 1.0e100, 1.0e-100],
      [1.0e250, 1.0e250],
      Some([-1.0e250, 0.0]),
      1.0e-300,
    ),
  )
  assert_true(
    r8_tfqmr_raises_extreme(
      2,
      [-2.0, 1.0e-200, 1.0e100, 0.0],
      [1.0e250, 0.1],
      None,
      1.0e-300,
    ),
  )
  assert_true(
    r8_tfqmr_raises_extreme(
      3,
      [1.0e-200, -0.1, 5.0e-324, 1.0e200, 1.0e-100, 0.0, 1.0, 1.0e-200, 3.0],
      [-2.0, 1.0e100, -0.1],
      Some([3.0, 0.0, 1.0e-300]),
      1.0e-12,
    ),
  )
  assert_true(
    r8_tfqmr_raises_extreme(
      3,
      [
        -1.0e250, 1.0e305, -1.0e308, -1.0e-250, -1.0e250, 1.0e-300, 1.0e305, -1.0e305,
        -1.0e-250,
      ],
      [-1.0e-250, 1.0e-300, 1.0e308],
      None,
      1.0e-300,
    ),
  )
  assert_true(
    r8_tfqmr_raises_extreme(
      4,
      [
        5.0e-324, -1.0e305, -1.0e-250, -1.0e308, -0.1, 1.0e-100, 1.0e250, 1.0e-100,
        5.0e307, -1.0e-250, 1.0e-250, 0.1, 1.0e-200, -2.0, 1.0e250, -1.0e308,
      ],
      [-2.0, 0.1, -5.0e307, 1.0e-300],
      None,
      1.0e-12,
    ),
  )
}
