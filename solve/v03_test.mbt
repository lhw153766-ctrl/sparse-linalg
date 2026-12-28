///|
test "SsorPrecond reduces CG and MINRES iterations and matches omega=1 on diagonal" {
  // Diagonal matrix with omega=1 must equal Jacobi (exact inverse).
  let diag_m = @csr.Csr::new(3, 3, [0, 1, 2, 3], [0, 1, 2], [2.0, 4.0, 8.0])
  let ssor_d = @solve.SsorPrecond::new(diag_m, omega=1.0)
  let r = [2.0, 8.0, 24.0]
  let z = ssor_d.apply(r)
  assert_eq(z, [1.0, 2.0, 3.0])
  // 20x20 Poisson grid: SSOR must cut CG iterations substantially vs Identity.
  let k = 20
  let n = k * k
  let c : @coo.Coo[Double] = @coo.Coo::empty(n, n)
  for row = 0; row < k; row = row + 1 {
    for col = 0; col < k; col = col + 1 {
      let v = row * k + col
      c.push(v, v, 4.0)
      if row > 0 {
        c.push(v, v - k, -1.0)
      }
      if row + 1 < k {
        c.push(v, v + k, -1.0)
      }
      if col > 0 {
        c.push(v, v - 1, -1.0)
      }
      if col + 1 < k {
        c.push(v, v + 1, -1.0)
      }
    }
  }
  let a = c.to_csr()
  let rhs : Array[Double] = Array::make(n, 1.0)
  let opts = @solve.SolverOptions::new(1.0e-10, 500)
  let cold = @solve.cg(a, rhs, options=opts)
  let ssor = @solve.Precond::Ssor(@solve.SsorPrecond::new(a, omega=1.5))
  let with_ssor = @solve.cg(a, rhs, options=opts, precond=ssor)
  assert_true(cold.converged && with_ssor.converged)
  assert_true(with_ssor.iterations * 2 <= cold.iterations)
  let mr = @solve.minres(
    a,
    rhs,
    options=opts,
    precond=@solve.Precond::Ssor(@solve.SsorPrecond::new(a, omega=1.2)),
  )
  assert_true(mr.converged)
  assert_true(mr.residual <= 1.0e-10)
}

///|
test "LuFactor solve_multi and refactorize preserve accuracy" {
  let c : @coo.Coo[Double] = @coo.Coo::empty(4, 4)
  let entries : Array[(Int32, Int32, Double)] = [
    (0, 0, 3.0),
    (0, 1, -1.0),
    (0, 3, 2.0),
    (1, 0, 2.0),
    (1, 1, 5.0),
    (1, 2, -1.0),
    (2, 1, -2.0),
    (2, 2, 4.0),
    (2, 3, 1.0),
    (3, 0, 1.0),
    (3, 2, -1.0),
    (3, 3, 6.0),
  ]
  for e in entries {
    c.push(e.0, e.1, e.2)
  }
  let a1 = c.to_csr()
  let f1 = @solve.LuFactor::new_with_amd(a1)
  let bs = [[1.0, 2.0, 3.0, 4.0], [-2.0, 0.5, 1.5, -1.0]]
  let xs = f1.solve_multi(bs)
  assert_eq(xs.length(), 2)
  for j = 0; j < 2; j = j + 1 {
    assert_true(@solve.relative_residual(a1, xs[j], bs[j]) < 1.0e-14)
  }
  // Modify entries with same pattern (even flipping signs) and refactorize.
  let c2 : @coo.Coo[Double] = @coo.Coo::empty(4, 4)
  for e in entries {
    let v = if e.0 == e.1 { -e.2 * 1.5 } else { e.2 * 0.75 }
    c2.push(e.0, e.1, v)
  }
  let a2 = c2.to_csr()
  let f2 = f1.refactorize(a2)
  let x2 = f2.solve(bs[0])
  assert_true(@solve.relative_residual(a2, x2, bs[0]) < 1.0e-14)
}
