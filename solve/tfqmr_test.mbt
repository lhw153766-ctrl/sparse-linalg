// Unit tests for the transpose-free QMR (TFQMR) solver.

///|
fn tfqmr_max_diff(a : Array[Double], b : Array[Double]) -> Double {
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
fn tfqmr_tridiag(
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
test "TFQMR solves diagonal and nonsymmetric systems with all preconditioners" {
  let n = 8
  let diag = tfqmr_tridiag(n, 2.0, 0.0, 0.0)
  let x_diag : Array[Double] = Array::makei(n, i => {
    if i % 2 == 0 {
      (i + 1).to_double()
    } else {
      -(i + 1).to_double()
    }
  })
  let b_diag = diag.spmv(x_diag)
  let opts = @solve.SolverOptions::new(1.0e-12, 200)
  let rd = @solve.tfqmr(diag, b_diag, options=opts)
  assert_true(rd.converged)
  assert_true(rd.residual <= 1.0e-12)
  assert_true(tfqmr_max_diff(rd.x, x_diag) < 1.0e-10)
  assert_true(
    Double::abs(rd.residual - @solve.relative_residual(diag, rd.x, b_diag)) <
    1.0e-14,
  )
  // Nonsymmetric advection-diffusion: all general preconditioner variants.
  let n2 = 20
  let adv = tfqmr_tridiag(n2, 4.0, -2.5, -0.5)
  let x_true : Array[Double] = Array::make(n2, 1.0)
  let b = adv.spmv(x_true)
  let opts2 = @solve.SolverOptions::new(1.0e-11, 1000)
  let preconds : Array[@solve.Precond] = [
    @solve.Precond::Identity,
    @solve.Precond::Jacobi(@solve.JacobiPrecond::new(adv)),
    @solve.Precond::Ilu0(@solve.Ilu0Precond::new(adv)),
    @solve.Precond::Ilut(@solve.IlutPrecond::new(adv)),
  ]
  for p in preconds {
    let res = @solve.tfqmr(adv, b, options=opts2, precond=p)
    assert_true(res.converged)
    assert_true(res.residual <= 1.0e-11)
    assert_true(tfqmr_max_diff(res.x, x_true) < 1.0e-8)
    assert_true(@solve.relative_residual(adv, res.x, b) <= 1.0e-11)
  }
  // Symmetric positive definite tridiagonal: IC(0) and SSOR variants.
  let spd = tfqmr_tridiag(16, 4.0, -1.0, -1.0)
  let xs : Array[Double] = Array::make(16, 1.0)
  let bs = spd.spmv(xs)
  let sym_preconds : Array[@solve.Precond] = [
    @solve.Precond::Ic0(@solve.Ic0Precond::new(spd)),
    @solve.Precond::Ssor(@solve.SsorPrecond::new(spd, omega=1.2)),
  ]
  for p in sym_preconds {
    let res = @solve.tfqmr(spd, bs, options=opts2, precond=p)
    assert_true(res.converged)
    assert_true(tfqmr_max_diff(res.x, xs) < 1.0e-8)
  }
}

///|
test "TFQMR supports warm starts and validates inputs" {
  let n = 12
  let a = tfqmr_tridiag(n, 4.0, -1.5, -0.5)
  let x_true : Array[Double] = Array::makei(n, i => (i + 1).to_double() * 0.1)
  let b = a.spmv(x_true)
  let opts = @solve.SolverOptions::new(1.0e-11, 500)
  let cold = @solve.tfqmr(a, b, options=opts)
  assert_true(cold.converged)
  // Exact initial guess should be accepted without iterations.
  let warm_exact = @solve.tfqmr(a, b, options=opts, initial=Some(x_true))
  assert_true(warm_exact.converged)
  assert_eq(warm_exact.iterations, 0)
  // Perturbed warm start should not need more iterations than a cold start.
  let x0 : Array[Double] = Array::makei(n, i => x_true[i] + 1.0e-3)
  let warm = @solve.tfqmr(a, b, options=opts, initial=Some(x0))
  assert_true(warm.converged)
  assert_true(warm.iterations <= cold.iterations)
  // Zero right-hand side.
  let rz = @solve.tfqmr(a, Array::make(n, 0.0), options=opts)
  assert_true(rz.converged)
  assert_eq(rz.iterations, 0)
  // Invalid initial length.
  let bad_init = try {
    let _ = @solve.tfqmr(a, b, options=opts, initial=Some([1.0, 2.0]))
    false
  } catch {
    @err.SparseError::DimensionMismatch(_) => true
    _ => false
  }
  assert_true(bad_init)
  // Non-finite initial guess.
  let bad_init_val = try {
    let bad = Array::make(n, 0.0)
    bad[0] = 0.0 / 0.0
    let _ = @solve.tfqmr(a, b, options=opts, initial=Some(bad))
    false
  } catch {
    @err.SparseError::UnsupportedMatrix(_) => true
    _ => false
  }
  assert_true(bad_init_val)
  // Invalid options and mismatched right-hand side.
  let bad_opts = try {
    let _ = @solve.tfqmr(a, b, options=@solve.SolverOptions::new(0.0, 10))
    false
  } catch {
    @err.SparseError::DimensionMismatch(_) => true
    _ => false
  }
  assert_true(bad_opts)
  let bad_b = try {
    let _ = @solve.tfqmr(a, [1.0, 2.0])
    false
  } catch {
    @err.SparseError::DimensionMismatch(_) => true
    _ => false
  }
  assert_true(bad_b)
  let bad_matrix = try {
    let bad = @csr.Csr::new(1, 1, [0, 1], [0], [0.0 / 0.0])
    let _ = @solve.tfqmr(bad, [1.0])
    false
  } catch {
    @err.SparseError::UnsupportedMatrix(_) => true
    _ => false
  }
  assert_true(bad_matrix)
  // Zero matrix with nonzero rhs has (r0*, v) == 0: clear breakdown error.
  let zero = @csr.Csr::new(3, 3, [0, 0, 0, 0], [], [])
  let breakdown = try {
    let _ = @solve.tfqmr(zero, [1.0, 2.0, 3.0])
    false
  } catch {
    @err.SparseError::UnsupportedMatrix(_) => true
    _ => false
  }
  assert_true(breakdown)
  // Budget exhaustion returns a finite non-converged result.
  let short = @solve.tfqmr(a, b, options=@solve.SolverOptions::new(1.0e-14, 1))
  assert_true(!short.converged)
  assert_eq(short.iterations, 1)
  assert_true(@solve.is_finite_val(short.residual))
}

///|
test "TFQMR normalizes subnormal and extreme-scale systems" {
  let n = 8
  let base = tfqmr_tridiag(n, 4.0, -1.0, -0.5)
  let x_true : Array[Double] = Array::make(n, 1.0)
  let opts = @solve.SolverOptions::new(1.0e-11, 500)
  // Tiny scale (subnormal system magnitude).
  let tiny_s = 1.0e-200
  let tiny = base.scale(tiny_s)
  let b_tiny = tiny.spmv(x_true)
  let r_tiny = @solve.tfqmr(tiny, b_tiny, options=opts)
  assert_true(r_tiny.converged)
  assert_true(tfqmr_max_diff(r_tiny.x, x_true) < 1.0e-8)
  // Huge scale (system magnitude above 1e100).
  let huge_s = 1.0e150
  let huge = base.scale(huge_s)
  let b_huge = huge.spmv(x_true)
  let r_huge = @solve.tfqmr(huge, b_huge, options=opts)
  assert_true(r_huge.converged)
  assert_true(tfqmr_max_diff(r_huge.x, x_true) < 1.0e-8)
  // Subnormal b with normal matrix also exercises the up-scaling path.
  let sub_b = base.spmv(x_true)
  for i = 0; i < n; i = i + 1 {
    sub_b[i] = sub_b[i] * 1.0e-310
  }
  let r_sub = @solve.tfqmr(base, sub_b, options=opts)
  assert_true(r_sub.converged)
  let x_scaled : Array[Double] = Array::makei(n, i => r_sub.x[i] / 1.0e-310)
  assert_true(tfqmr_max_diff(x_scaled, x_true) < 1.0e-8)
}
