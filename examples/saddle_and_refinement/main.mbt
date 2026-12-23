// v0.4.0 showcase: sparse symmetric indefinite LDL^T with AMD, iterative
// refinement with compensated residuals, and TFQMR vs GMRES/BiCGSTAB.
//
// Run from the project root:
//   moon run examples/saddle_and_refinement

///|
fn main raise {
  run()
}

///|
fn max_abs_diff(a : Array[Double], b : Array[Double]) -> Double {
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
fn run() -> Unit raise @err.SparseError {
  let opts = @solve.SolverOptions::new(1.0e-10, 1000)

  // 1. Symmetric indefinite saddle-point system [[H, B^T], [B, 0]].
  let p = 8
  let q = 4
  let n1 = p + q
  let c1 : @coo.Coo[Double] = @coo.Coo::empty(n1, n1)
  for i = 0; i < p; i = i + 1 {
    c1.push(i, i, 4.0)
    if i + 1 < p {
      c1.push(i, i + 1, -1.0)
      c1.push(i + 1, i, -1.0)
    }
  }
  for r = 0; r < q; r = r + 1 {
    for k = 0; k < 3; k = k + 1 {
      let col = r + k
      if col < p {
        let v = if k == 0 { 1.0 } else if k == 1 { 0.5 } else { -0.25 }
        c1.push(p + r, col, v)
        c1.push(col, p + r, v)
      }
    }
  }
  let saddle = c1.to_csr()
  let xt1 : Array[Double] = Array::makei(n1, i => {
    if i < p {
      1.0 + 0.1 * i.to_double()
    } else {
      -0.5 - 0.25 * (i - p).to_double()
    }
  })
  let b1 = saddle.spmv(xt1)
  let fd = @solve.LdltFactor::new_with_amd(saddle)
  let xd = fd.solve(b1)
  let (pos, neg, zero) = fd.inertia()
  println("1. Saddle-point LDL^T (new_with_amd, n=12)")
  println("   inertia = (\{pos}, \{neg}, \{zero}), factor nnz = \{fd.nnz()}")
  println(
    "   LDLT residual = \{@solve.relative_residual(saddle, xd, b1)}, max error = \{max_abs_diff(xd, xt1)}",
  )
  let mr = @solve.minres(saddle, b1, options=opts)
  println(
    "   MINRES converged = \{mr.converged}, iterations = \{mr.iterations}, residual = \{mr.residual}, max error = \{max_abs_diff(mr.x, xt1)}",
  )

  // 2. Ill-conditioned nonsymmetric system: signed-row Pascal matrix.
  let n2 = 8
  let c2 : @coo.Coo[Double] = @coo.Coo::empty(n2, n2)
  for i = 0; i < n2; i = i + 1 {
    let row_sign = if i % 2 == 0 { 1.0 } else { -1.0 }
    for j = 0; j < n2; j = j + 1 {
      let mut binom = 1.0
      for k = 1; k <= i; k = k + 1 {
        binom = binom * (j + k).to_double() / k.to_double()
      }
      c2.push(i, j, row_sign * binom)
    }
  }
  let ill = c2.to_csr()
  let xt2 : Array[Double] = Array::make(n2, 1.0)
  let b2 = ill.spmv(xt2)
  let flu = @solve.LuFactor::new(ill)
  let x_single = flu.solve(b2)
  let r_single = @solve.relative_residual(ill, x_single, b2)
  let (x_ref, r_ref) = flu.solve_refined(ill, b2, max_steps=5)
  println("2. Ill-conditioned nonsymmetric signed Pascal system (n=8)")
  println(
    "   solve        : residual = \{r_single}, max error = \{max_abs_diff(x_single, xt2)}",
  )
  println(
    "   solve_refined: residual = \{r_ref}, max error = \{max_abs_diff(x_ref, xt2)}",
  )

  // 3. Nonsymmetric convection-diffusion on a 10x10 grid, with ILU(0)/ILUT.
  let k = 10
  let n3 = k * k
  let c3 : @coo.Coo[Double] = @coo.Coo::empty(n3, n3)
  let peclet = 1.5
  for row = 0; row < k; row = row + 1 {
    for col = 0; col < k; col = col + 1 {
      let v = row * k + col
      c3.push(v, v, 4.0)
      if row > 0 {
        c3.push(v, v - k, -1.0)
      }
      if row + 1 < k {
        c3.push(v, v + k, -1.0)
      }
      if col > 0 {
        c3.push(v, v - 1, -1.0 - peclet)
      }
      if col + 1 < k {
        c3.push(v, v + 1, -1.0 + peclet)
      }
    }
  }
  let adv = c3.to_csr()
  let b3 : Array[Double] = Array::make(n3, 1.0)
  let ilu0 = @solve.Precond::Ilu0(@solve.Ilu0Precond::new(adv))
  let ilut = @solve.Precond::Ilut(@solve.IlutPrecond::new(adv))
  let rb_id = @solve.bicgstab(adv, b3, options=opts)
  let rg_id = @solve.gmres(adv, b3, options=opts)
  let rt_id = @solve.tfqmr(adv, b3, options=opts)
  let rb_ilu0 = @solve.bicgstab(adv, b3, options=opts, precond=ilu0)
  let rg_ilu0 = @solve.gmres(adv, b3, options=opts, precond=ilu0)
  let rt_ilu0 = @solve.tfqmr(adv, b3, options=opts, precond=ilu0)
  let rb_ilut = @solve.bicgstab(adv, b3, options=opts, precond=ilut)
  let rg_ilut = @solve.gmres(adv, b3, options=opts, precond=ilut)
  let rt_ilut = @solve.tfqmr(adv, b3, options=opts, precond=ilut)
  println("3. 10x10 convection-diffusion (n=100, Pe=1.5), tol=1e-10")
  println(
    "   identity : BiCGSTAB \{rb_id.iterations} it, GMRES \{rg_id.iterations}, TFQMR \{rt_id.iterations} (conv=\{rt_id.converged}, res=\{rt_id.residual})",
  )
  println(
    "   ILU(0)   : BiCGSTAB \{rb_ilu0.iterations} it, GMRES \{rg_ilu0.iterations}, TFQMR \{rt_ilu0.iterations} (conv=\{rt_ilu0.converged}, res=\{rt_ilu0.residual})",
  )
  println(
    "   ILUT     : BiCGSTAB \{rb_ilut.iterations} it, GMRES \{rg_ilut.iterations}, TFQMR \{rt_ilut.iterations} (conv=\{rt_ilut.converged}, res=\{rt_ilut.residual})",
  )
}
