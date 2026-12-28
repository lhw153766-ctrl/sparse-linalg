// Benchmarks for the sparse eigenvalue solvers on a 14x14 2D grid Dirichlet
// Laplacian (196 unknowns). Matrices are assembled once outside the timed
// closures; each timing covers the complete solver call.
//
// Run with:
//
//   moon bench --target wasm-gc --release

///|
fn bench_eigen_grid(k : Int32) -> @csr.Csr[Double] {
  let n = k * k
  let rp : Array[Int32] = Array::make(n + 1, 0)
  let ci : Array[Int32] = Array(capacity=5 * n)
  let va : Array[Double] = Array(capacity=5 * n)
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
fn bench_eigen_identity(n : Int32) -> @csr.Csr[Double] {
  let rp : Array[Int32] = Array::make(n + 1, 0)
  let ci : Array[Int32] = Array::make(n, 0)
  let va : Array[Double] = Array::make(n, 1.0)
  for i = 0; i < n; i = i + 1 {
    ci[i] = i
    rp[i + 1] = i + 1
  }
  @csr.Csr::new_unchecked(n, n, rp, ci, va)
}

///|
test "bench sparse eigenvalue solvers" (b : @bench.T) {
  let k = 14
  let n = k * k
  let a = bench_eigen_grid(k)
  let m = bench_eigen_identity(n)
  b.bench(name="lanczos, 2 smallest, 196-node grid", fn() {
    b.keep(
      @eigen.lanczos(
        a,
        2,
        which=@eigen.WhichEigen::SmallestAlgebraic,
        max_iter=60,
        tol=1.0e-8,
      ).iterations,
    ) catch {
      _ => ()
    }
  })
  b.bench(name="lanczos_shift_invert, near 0, 196-node grid", fn() {
    b.keep(
      @eigen.lanczos_shift_invert(a, 0.0, 2, max_iter=40, tol=1.0e-8).iterations,
    ) catch {
      _ => ()
    }
  })
  b.bench(name="lanczos_generalized M=I, 196-node grid", fn() {
    b.keep(
      @eigen.lanczos_generalized(
        a,
        m,
        2,
        which=@eigen.WhichEigen::SmallestAlgebraic,
        max_iter=60,
        tol=1.0e-8,
      ).iterations,
    ) catch {
      _ => ()
    }
  })
  b.bench(name="arnoldi_eigen, 2 largest, 196-node grid", fn() {
    b.keep(
      @eigen.arnoldi_eigen(
        a,
        2,
        which=@eigen.WhichNonsym::LargestReal,
        krylov_dim=30,
        max_restarts=4,
        tol=1.0e-8,
      ).iterations,
    ) catch {
      _ => ()
    }
  })
}
