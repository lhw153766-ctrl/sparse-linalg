// Non-symmetric 2D advection-diffusion solved with:
//   1. Gilbert-Peierls sparse LU (natural ordering)
//   2. Gilbert-Peierls sparse LU with AMD fill-reducing ordering
//   3. Restarted GMRES with ILU(0) vs ILUT(p, tau) preconditioners
//
// Run from the project root:
//   moon run examples/sparse_lu

///|
const GRID : Int32 = 20

///|
fn main raise {
  let k = GRID
  let n = k * k
  let beta = 1.5
  let coo : @coo.Coo[Double] = @coo.Coo::empty(n, n)
  for r = 0; r < k; r = r + 1 {
    for c = 0; c < k; c = c + 1 {
      let id = r * k + c
      coo.push(id, id, 4.0 + 2.0 * beta)
      if r > 0 {
        coo.push(id, id - k, -1.0 - beta)
      }
      if c > 0 {
        coo.push(id, id - 1, -1.0 - beta)
      }
      if c + 1 < k {
        coo.push(id, id + 1, -1.0 + 0.5 * beta)
      }
      if r + 1 < k {
        coo.push(id, id + k, -1.0 + 0.5 * beta)
      }
    }
  }
  let a = coo.to_csr()
  let b : Array[Double] = Array::makei(n, i => (i % 7 + 1).to_double() * 0.5)
  println(
    "2D advection-diffusion (\{k}x\{k} = \{n} unknowns, nnz = \{a.nnz()})",
  )
  let f_nat = @solve.LuFactor::new(a)
  let x_nat = f_nat.solve(b)
  let res_nat = @solve.relative_residual(a, x_nat, b)
  println(
    "  LU (natural) : factor nnz = \{f_nat.nnz()} (L=\{f_nat.l_nnz()}, U=\{f_nat.u_nnz()}), rel_res = \{res_nat}",
  )
  let f_amd = @solve.LuFactor::new_with_amd(a)
  let x_amd = f_amd.solve(b)
  let res_amd = @solve.relative_residual(a, x_amd, b)
  let ratio = f_amd.nnz().to_double() / f_nat.nnz().to_double() * 100.0
  println(
    "  LU (AMD)     : factor nnz = \{f_amd.nnz()} (L=\{f_amd.l_nnz()}, U=\{f_amd.u_nnz()}, \{ratio}% of natural), rel_res = \{res_amd}",
  )
  let opts = @solve.SolverOptions::new(1.0e-10, 500)
  let r_ilu0 = @solve.gmres(
    a,
    b,
    options=opts,
    precond=@solve.Precond::Ilu0(@solve.Ilu0Precond::new(a)),
    restart=30,
  )
  println(
    "  GMRES+ILU(0) : iters = \{r_ilu0.iterations}, converged = \{r_ilu0.converged}, rel_res = \{r_ilu0.residual}",
  )
  let ilut = @solve.IlutPrecond::new(a, fill=12, drop_tol=1.0e-4)
  let r_ilut = @solve.gmres(
    a,
    b,
    options=opts,
    precond=@solve.Precond::Ilut(ilut),
    restart=30,
  )
  println(
    "  GMRES+ILUT   : nnz = \{ilut.nnz()}, iters = \{r_ilut.iterations}, converged = \{r_ilut.converged}, rel_res = \{r_ilut.residual}",
  )
}
