// Tests for IC(0) and ILUT(p, tau) preconditioners.

///|
fn make_poisson_2d(k : Int32) -> @csr.Csr[Double] {
  let n = k * k
  let rp : Array[Int32] = Array::make(n + 1, 0)
  let ci : Array[Int32] = []
  let va : Array[Double] = []
  for r = 0; r < k; r = r + 1 {
    for c = 0; c < k; c = c + 1 {
      let id = r * k + c
      if r > 0 {
        ci.push(id - k)
        va.push(-1.0)
      }
      if c > 0 {
        ci.push(id - 1)
        va.push(-1.0)
      }
      ci.push(id)
      va.push(4.0)
      if c + 1 < k {
        ci.push(id + 1)
        va.push(-1.0)
      }
      if r + 1 < k {
        ci.push(id + k)
        va.push(-1.0)
      }
      rp[id + 1] = ci.length()
    }
  }
  @csr.Csr::new_unchecked(n, n, rp, ci, va)
}

///|
fn make_advection_diffusion_2d(k : Int32, beta : Double) -> @csr.Csr[Double] {
  let n = k * k
  let rp : Array[Int32] = Array::make(n + 1, 0)
  let ci : Array[Int32] = []
  let va : Array[Double] = []
  for r = 0; r < k; r = r + 1 {
    for c = 0; c < k; c = c + 1 {
      let id = r * k + c
      if r > 0 {
        ci.push(id - k)
        va.push(-1.0 - beta)
      }
      if c > 0 {
        ci.push(id - 1)
        va.push(-1.0 - beta)
      }
      ci.push(id)
      va.push(4.0 + 2.0 * beta)
      if c + 1 < k {
        ci.push(id + 1)
        va.push(-1.0 + 0.5 * beta)
      }
      if r + 1 < k {
        ci.push(id + k)
        va.push(-1.0 + 0.5 * beta)
      }
      rp[id + 1] = ci.length()
    }
  }
  @csr.Csr::new_unchecked(n, n, rp, ci, va)
}

///|
test "ic0 is symmetric positive definite and accelerates cg on 2D Poisson" {
  let a = make_poisson_2d(15)
  let n = a.nrows()
  let ic0 = @solve.Ic0Precond::new(a)
  // Verify symmetry: x^T M^-1 y == y^T M^-1 x.
  let x : Array[Double] = Array::makei(n, i => (i % 7 - 3).to_double() + 0.5)
  let y : Array[Double] = Array::makei(n, i => (i % 5 - 2).to_double() * 0.7)
  let lhs = @solve.dot(x, ic0.apply(y))
  let rhs = @solve.dot(y, ic0.apply(x))
  inspect(Double::abs(lhs - rhs) < 1.0e-11, content="true")
  // Verify positive definiteness on x.
  inspect(@solve.dot(x, ic0.apply(x)) > 0.0, content="true")
  let b : Array[Double] = Array::make(n, 1.0)
  let opts = @solve.SolverOptions::new(1.0e-10, 500)
  let plain = @solve.cg(a, b, options=opts)
  let precond = @solve.cg(a, b, options=opts, precond=@solve.Precond::Ic0(ic0))
  inspect(plain.converged, content="true")
  inspect(precond.converged, content="true")
  inspect(precond.iterations < plain.iterations, content="true")
  inspect(@solve.relative_residual(a, precond.x, b) <= 1.0e-10, content="true")
}

///|
test "ic0 rejects asymmetric and indefinite matrices" {
  let asym = make_advection_diffusion_2d(4, 2.0)
  let mut got_asym = false
  try {
    let _ = @solve.Ic0Precond::new(asym)
  } catch {
    @err.SparseError::UnsupportedMatrix(_) => got_asym = true
    _ => ()
  }
  inspect(got_asym, content="true")
  let indef : @csr.Csr[Double] = @csr.Csr::new(2, 2, [0, 2, 4], [0, 1, 0, 1], [
    1.0, 3.0, 3.0, 1.0,
  ])
  let mut got_npd = false
  try {
    let _ = @solve.Ic0Precond::new(indef)
  } catch {
    @err.SparseError::NotPositiveDefinite(_, _) => got_npd = true
    _ => ()
  }
  inspect(got_npd, content="true")
  // Adding a positive diagonal shift makes it factorable.
  let shifted = @solve.Ic0Precond::new(indef, shift=5.0)
  inspect(shifted.nnz(), content="3")
}

///|
test "ilut exact limit solves in 1 gmres iteration" {
  let a = make_advection_diffusion_2d(6, 1.5)
  let n = a.nrows()
  let b : Array[Double] = Array::makei(n, i => (i + 1).to_double())
  // With fill = n and drop_tol = 0.0, ILUT becomes an exact LU factorization.
  let ilut = @solve.IlutPrecond::new(a, fill=n, drop_tol=0.0)
  let res = @solve.gmres(
    a,
    b,
    options=@solve.SolverOptions::new(1.0e-12, 50),
    precond=@solve.Precond::Ilut(ilut),
    restart=10,
  )
  inspect(res.converged, content="true")
  inspect(res.iterations, content="1")
  inspect(@solve.relative_residual(a, res.x, b) < 1.0e-12, content="true")
}

///|
test "ilut beats ilu0 on non-symmetric advection-diffusion" {
  let a = make_advection_diffusion_2d(12, 1.2)
  let n = a.nrows()
  let b : Array[Double] = Array::make(n, 1.0)
  let opts = @solve.SolverOptions::new(1.0e-10, 500)
  let r_ilu0 = @solve.gmres(
    a,
    b,
    options=opts,
    precond=@solve.Precond::for_matrix("ilu0", a),
    restart=25,
  )
  let ilut = @solve.IlutPrecond::new(a, fill=12, drop_tol=1.0e-4)
  let r_ilut = @solve.gmres(
    a,
    b,
    options=opts,
    precond=@solve.Precond::Ilut(ilut),
    restart=25,
  )
  inspect(r_ilu0.converged, content="true")
  inspect(r_ilut.converged, content="true")
  inspect(r_ilut.iterations < r_ilu0.iterations, content="true")
  inspect(
    @solve.Precond::for_matrix("ic0", make_poisson_2d(4)).name(),
    content="ic0",
  )
  inspect(@solve.Precond::for_matrix("ilut", a).name(), content="ilut")
}

///|
test "ilut rejects invalid parameters" {
  let a = make_poisson_2d(3)
  let mut bad_fill = false
  try {
    let _ = @solve.IlutPrecond::new(a, fill=-1)
  } catch {
    @err.SparseError::DimensionMismatch(_) => bad_fill = true
    _ => ()
  }
  inspect(bad_fill, content="true")
  let mut bad_tol = false
  try {
    let _ = @solve.IlutPrecond::new(a, drop_tol=-0.1)
  } catch {
    @err.SparseError::DimensionMismatch(_) => bad_tol = true
    _ => ()
  }
  inspect(bad_tol, content="true")
}
