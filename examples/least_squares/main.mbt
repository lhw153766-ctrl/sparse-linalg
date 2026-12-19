// Overdetermined rectangular sparse least squares with LSQR (undamped and
// Tikhonov damped).
//
// Run from the project root:
//   moon run examples/least_squares

///|
fn main raise {
  let m = 120
  let n = 40
  let coo : @coo.Coo[Double] = @coo.Coo::empty(m, n)
  for r = 0; r < m; r = r + 1 {
    let c0 = r % n
    let c1 = (r * 7 + 3) % n
    let c2 = (r * 13 + 11) % n
    coo.push(r, c0, 2.5)
    coo.push(r, c1, if r % 2 == 0 { 0.8 } else { -0.6 })
    coo.push(r, c2, 0.4)
  }
  let a = coo.to_csr()
  let at = @csc.Csc::from_csr(a)
  let x_true : Array[Double] = Array::makei(n, i => {
    (i % 5 - 2).to_double() * 0.5 + 1.0
  })
  let b_clean = a.spmv(x_true)
  // Add deterministic oscillatory perturbation so the system is inconsistent.
  let b_noisy : Array[Double] = Array::makei(m, i => {
    let noise = if i % 3 == 0 {
      0.05
    } else if i % 3 == 1 {
      -0.03
    } else {
      0.01
    }
    b_clean[i] + noise
  })
  println("Sparse least squares (\{m}x\{n}, nnz = \{a.nnz()})")
  let opts = @solve.SolverOptions::new(1.0e-11, 500)
  let r_plain = @solve.lsqr(a, b_noisy, options=opts)
  let res_vec = @solve.sub_vec(b_noisy, a.spmv(r_plain.x))
  let grad_plain = @solve.norm2(at.spmv_transpose(res_vec))
  let err_plain = @solve.norm2(@solve.sub_vec(r_plain.x, x_true))
  println(
    "  undamped : iters = \{r_plain.iterations}, converged = \{r_plain.converged}, ||A^T r|| = \{grad_plain}, ||x - x_true|| = \{err_plain}",
  )
  let damp = 0.5
  let r_damped = @solve.lsqr(a, b_noisy, options=opts, damp~)
  let res_d = @solve.sub_vec(b_noisy, a.spmv(r_damped.x))
  let grad_d = at.spmv_transpose(res_d)
  @solve.axpy(-damp * damp, r_damped.x, grad_d)
  println(
    "  damped   : damp = \{damp}, iters = \{r_damped.iterations}, converged = \{r_damped.converged}, ||grad|| = \{@solve.norm2(grad_d)}, ||x|| = \{@solve.norm2(r_damped.x)}",
  )
}
