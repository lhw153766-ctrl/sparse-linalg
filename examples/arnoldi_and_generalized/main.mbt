///|
fn main raise {
  run()
}

///|
fn run() -> Unit raise @err.SparseError {
  // 1. Nonsymmetric 2D advection-diffusion spectrum via Arnoldi.
  let k = 8
  let n = k * k
  let c : @coo.Coo[Double] = @coo.Coo::empty(n, n)
  let peclet = 1.5
  for r = 0; r < k; r = r + 1 {
    for col = 0; col < k; col = col + 1 {
      let v = r * k + col
      c.push(v, v, 4.0)
      if r > 0 {
        c.push(v, v - k, -1.0)
      }
      if r + 1 < k {
        c.push(v, v + k, -1.0)
      }
      if col > 0 {
        c.push(v, v - 1, -1.0 - peclet)
      }
      if col + 1 < k {
        c.push(v, v + 1, -1.0 + peclet)
      }
    }
  }
  let adv = c.to_csr()
  let ar = @eigen.arnoldi_eigen(
    adv,
    4,
    which=@eigen.WhichNonsym::SmallestReal,
    krylov_dim=48,
    tol=1.0e-10,
  )
  println("1. 2D advection-diffusion (8x8 = 64 unknowns, Pe=1.5) via Arnoldi")
  println(
    "   converged = " +
    ar.converged.to_string() +
    "/4 in " +
    ar.iterations.to_string() +
    " matvecs",
  )
  for i = 0; i < ar.values.length(); i = i + 1 {
    let ev = ar.values[i]
    println(
      "   lambda_" +
      i.to_string() +
      " = " +
      ev.re.to_string() +
      " + " +
      ev.im.to_string() +
      "i  (res = " +
      ar.residuals[i].to_string() +
      ")",
    )
  }
  // 2. Generalized symmetric eigenproblem: 1D elastic rod K x = lambda M x.
  let m_n = 24
  let kc : @coo.Coo[Double] = @coo.Coo::empty(m_n, m_n)
  let mc : @coo.Coo[Double] = @coo.Coo::empty(m_n, m_n)
  for i = 0; i < m_n; i = i + 1 {
    kc.push(i, i, 2.0)
    mc.push(i, i, 4.0 / 6.0)
    if i > 0 {
      kc.push(i, i - 1, -1.0)
      mc.push(i, i - 1, 1.0 / 6.0)
    }
    if i + 1 < m_n {
      kc.push(i, i + 1, -1.0)
      mc.push(i, i + 1, 1.0 / 6.0)
    }
  }
  let k_mat = kc.to_csr()
  let m_mat = mc.to_csr()
  let gen = @eigen.lanczos_generalized(
    k_mat,
    m_mat,
    3,
    which=@eigen.WhichEigen::SmallestAlgebraic,
    tol=1.0e-10,
  )
  println("2. 1D FEM consistent-mass rod K x = lambda M x (24 DOFs)")
  println(
    "   converged = " +
    gen.converged.to_string() +
    "/3 in " +
    gen.iterations.to_string() +
    " iters",
  )
  for i = 0; i < gen.values.length(); i = i + 1 {
    let theta = (i + 1).to_double() * @math.PI / (m_n + 1).to_double()
    let exact = 2.0 *
      (1.0 - @math.cos(theta)) /
      ((4.0 + 2.0 * @math.cos(theta)) / 6.0)
    println(
      "   lambda_" +
      i.to_string() +
      " = " +
      gen.values[i].to_string() +
      "  (err = " +
      Double::abs(gen.values[i] - exact).to_string() +
      ", res = " +
      gen.residuals[i].to_string() +
      ")",
    )
  }
  // 3. SSOR preconditioner comparison on 20x20 Poisson grid.
  let pk = 20
  let pn = pk * pk
  let pc : @coo.Coo[Double] = @coo.Coo::empty(pn, pn)
  for r = 0; r < pk; r = r + 1 {
    for col = 0; col < pk; col = col + 1 {
      let v = r * pk + col
      pc.push(v, v, 4.0)
      if r > 0 {
        pc.push(v, v - pk, -1.0)
      }
      if r + 1 < pk {
        pc.push(v, v + pk, -1.0)
      }
      if col > 0 {
        pc.push(v, v - 1, -1.0)
      }
      if col + 1 < pk {
        pc.push(v, v + 1, -1.0)
      }
    }
  }
  let pa = pc.to_csr()
  let rhs : Array[Double] = Array::make(pn, 1.0)
  let opts = @solve.SolverOptions::new(1.0e-10, 500)
  let r_id = @solve.cg(pa, rhs, options=opts)
  let r_ssor = @solve.cg(
    pa,
    rhs,
    options=opts,
    precond=@solve.Precond::Ssor(@solve.SsorPrecond::new(pa, omega=1.5)),
  )
  let r_ic0 = @solve.cg(
    pa,
    rhs,
    options=opts,
    precond=@solve.Precond::Ic0(@solve.Ic0Precond::new(pa)),
  )
  println("3. 20x20 Poisson CG iterations (tol=1e-10)")
  println(
    "   identity = " +
    r_id.iterations.to_string() +
    ", ssor(1.5) = " +
    r_ssor.iterations.to_string() +
    ", ic0 = " +
    r_ic0.iterations.to_string(),
  )
}
