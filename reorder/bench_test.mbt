// Benchmarks for the fill-reducing orderings: RCM versus AMD on a 2D grid
// and on a star graph. Matrices and adjacency structures are built once
// outside the timed closures; each timing covers the full ordering call
// (including its returned permutation array).
//
// Run with:
//
//   moon bench --target wasm-gc --release

///|
fn bench_reorder_grid(k : Int32) -> @csr.Csr[Double] {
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
fn bench_reorder_star(leaves : Int32) -> @csr.Csr[Double] {
  let n = leaves + 1
  let rp : Array[Int32] = Array::make(n + 1, 0)
  let ci : Array[Int32] = Array(capacity=2 * leaves)
  let va : Array[Double] = Array(capacity=2 * leaves)
  // Center 0 connects to every leaf 1..n-1.
  for j = 1; j < n; j = j + 1 {
    ci.push(j)
    va.push(1.0)
  }
  rp[1] = ci.length()
  for i = 1; i < n; i = i + 1 {
    ci.push(0)
    va.push(1.0)
    rp[i + 1] = ci.length()
  }
  @csr.Csr::new_unchecked(n, n, rp, ci, va)
}

///|
test "bench reordering RCM versus AMD" (b : @bench.T) {
  let grid = bench_reorder_grid(30)
  let star = bench_reorder_star(300)
  b.bench(name="RCM 30x30 grid (900 nodes)", fn() {
    b.keep(@reorder.reverse_cuthill_mckee(grid).length()) catch {
      _ => ()
    }
  })
  b.bench(name="AMD 30x30 grid (900 nodes)", fn() {
    b.keep(@reorder.approximate_minimum_degree(grid).length()) catch {
      _ => ()
    }
  })
  b.bench(name="RCM 301-node star", fn() {
    b.keep(@reorder.reverse_cuthill_mckee(star).length()) catch {
      _ => ()
    }
  })
  b.bench(name="AMD 301-node star", fn() {
    b.keep(@reorder.approximate_minimum_degree(star).length()) catch {
      _ => ()
    }
  })
}
