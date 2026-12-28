// Tests for MINRES and LSQR Krylov solvers.

///|
fn vec_err(a : Array[Double], b : Array[Double]) -> Double {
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
test "minres solves symmetric indefinite saddle-point system" {
  // [[2, 1, 1], [1, 3, -1], [1, -1, 0]] has positive and negative eigenvalues.
  let s : @csr.Csr[Double] = @csr.Csr::new(
    3,
    3,
    [0, 3, 6, 8],
    [0, 1, 2, 0, 1, 2, 0, 1],
    [2.0, 1.0, 1.0, 1.0, 3.0, -1.0, 1.0, -1.0],
  )
  let x_true = [1.5, -0.5, 2.0]
  let b = s.spmv(x_true)
  let res = @solve.minres(s, b, options=@solve.SolverOptions::new(1.0e-11, 50))
  inspect(res.converged, content="true")
  inspect(res.residual <= 1.0e-11, content="true")
  inspect(vec_err(res.x, x_true) < 1.0e-10, content="true")
  // Verify CG rejects the same indefinite system.
  let cg_failed = try {
    let r = @solve.cg(s, b)
    !r.converged
  } catch {
    @err.SparseError::UnsupportedMatrix(_) => true
    _ => false
  }
  inspect(cg_failed, content="true")
}

///|
test "minres supports Jacobi and IC(0) preconditioners on shifted SPD grid" {
  let n = 100
  let k = 10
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
  let a = @csr.Csr::new_unchecked(n, n, rp, ci, va)
  let b : Array[Double] = Array::make(n, 1.0)
  let opts = @solve.SolverOptions::new(1.0e-10, 500)
  let r_id = @solve.minres(a, b, options=opts)
  let r_jac = @solve.minres(
    a,
    b,
    options=opts,
    precond=@solve.Precond::Jacobi(@solve.JacobiPrecond::new(a)),
  )
  let r_ic0 = @solve.minres(
    a,
    b,
    options=opts,
    precond=@solve.Precond::Ic0(@solve.Ic0Precond::new(a)),
  )
  inspect(r_id.converged, content="true")
  inspect(r_jac.converged, content="true")
  inspect(r_ic0.converged, content="true")
  inspect(r_ic0.iterations < r_id.iterations, content="true")
  inspect(vec_err(r_ic0.x, r_id.x) < 1.0e-8, content="true")
}

///|
test "minres rejects non-symmetric matrix and ILU preconditioners" {
  let asym : @csr.Csr[Double] = @csr.Csr::new(2, 2, [0, 2, 4], [0, 1, 0, 1], [
    3.0, 2.0, 1.0, 4.0,
  ])
  let mut got_asym = false
  try {
    let _ = @solve.minres(asym, [1.0, 1.0])
  } catch {
    @err.SparseError::UnsupportedMatrix(_) => got_asym = true
    _ => ()
  }
  inspect(got_asym, content="true")
  let sym : @csr.Csr[Double] = @csr.Csr::new(2, 2, [0, 2, 4], [0, 1, 0, 1], [
    4.0, 1.0, 1.0, 3.0,
  ])
  let mut got_ilu = false
  try {
    let _ = @solve.minres(
      sym,
      [1.0, 1.0],
      precond=@solve.Precond::Ilu0(@solve.Ilu0Precond::new(sym)),
    )
  } catch {
    @err.SparseError::UnsupportedMatrix(_) => got_ilu = true
    _ => ()
  }
  inspect(got_ilu, content="true")
}

///|
test "lsqr solves overdetermined consistent and inconsistent systems" {
  // 5x3 overdetermined matrix
  let a : @csr.Csr[Double] = @csr.Csr::new(
    5,
    3,
    [0, 2, 4, 6, 8, 10],
    [0, 1, 1, 2, 0, 2, 0, 1, 1, 2],
    [2.0, 1.0, 3.0, -1.0, 1.0, 2.0, -1.0, 2.0, 1.0, 4.0],
  )
  let x_true = [1.0, -2.0, 0.5]
  let b_cons = a.spmv(x_true)
  let r_cons = @solve.lsqr(
    a,
    b_cons,
    options=@solve.SolverOptions::new(1.0e-11, 100),
  )
  inspect(r_cons.converged, content="true")
  inspect(vec_err(r_cons.x, x_true) < 1.0e-10, content="true")
  // Inconsistent RHS: verify normal equations A^T (b - A x) = 0.
  let b_inc = [3.0, -5.0, 1.0, 2.5, -1.2]
  let r_inc = @solve.lsqr(
    a,
    b_inc,
    options=@solve.SolverOptions::new(1.0e-11, 100),
  )
  inspect(r_inc.converged, content="true")
  let residual_vec = @solve.sub_vec(b_inc, a.spmv(r_inc.x))
  let normal_grad = @csc.Csc::from_csr(a).spmv_transpose(residual_vec)
  inspect(@solve.norm2(normal_grad) < 1.0e-10, content="true")
}

///|
test "lsqr solves Tikhonov damped least squares" {
  let a : @csr.Csr[Double] = @csr.Csr::new(
    4,
    3,
    [0, 2, 4, 6, 8],
    [0, 1, 1, 2, 0, 2, 0, 1],
    [3.0, 1.0, 2.0, -1.0, 1.0, 2.0, -1.0, 2.0],
  )
  let b = [1.0, -2.0, 3.0, 0.5]
  let damp = 0.5
  let res = @solve.lsqr(
    a,
    b,
    damp~,
    options=@solve.SolverOptions::new(1.0e-11, 100),
  )
  inspect(res.converged, content="true")
  // Check (A^T A + damp^2 I) x == A^T b.
  let r_vec = @solve.sub_vec(b, a.spmv(res.x))
  let grad = @csc.Csc::from_csr(a).spmv_transpose(r_vec)
  @solve.axpy(-damp * damp, res.x, grad)
  inspect(@solve.norm2(grad) < 1.0e-10, content="true")
}

///|
test "lsqr finds minimum-norm solution of underdetermined system" {
  // 2x4 underdetermined matrix: rows are orthogonal.
  // Row 0: [1, 1, 0, 0] x = 2
  // Row 1: [0, 0, 1, 3] x = 10
  // Minimum-norm solution: [1, 1, 1, 3]
  let a : @csr.Csr[Double] = @csr.Csr::new(2, 4, [0, 2, 4], [0, 1, 2, 3], [
    1.0, 1.0, 1.0, 3.0,
  ])
  let b = [2.0, 10.0]
  let res = @solve.lsqr(a, b, options=@solve.SolverOptions::new(1.0e-12, 50))
  inspect(res.converged, content="true")
  inspect(vec_err(res.x, [1.0, 1.0, 1.0, 3.0]) < 1.0e-11, content="true")
}
