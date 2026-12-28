// Tests for Approximate Minimum Degree (AMD) fill-reducing ordering and
// vector permutation helpers.

///|
/// Count the exact number of non-zeros in the lower-triangular Cholesky factor
/// of the symmetric pattern of `a` (including the diagonal), without factoring
/// numerically. Used here to measure fill-in without introducing a dependency
/// cycle between `reorder` and `solve`.
fn symbolic_chol_nnz(a : @csr.Csr[Double]) -> Int32 {
  let n = a.nrows()
  if n == 0 {
    return 0
  }
  let rp = a.row_ptr()
  let ci = a.col_idx()
  // Build undirected adjacency sets above diagonal (row -> set of cols > row).
  let upper : Array[Array[Int32]] = Array::makei(n, _ => [])
  for i = 0; i < n; i = i + 1 {
    for k = rp[i]; k < rp[i + 1]; k = k + 1 {
      let j = ci[k]
      if j > i {
        upper[i].push(j)
      } else if j < i {
        upper[j].push(i)
      }
    }
  }
  let mut nnz = n
  for i = 0; i < n; i = i + 1 {
    let row = upper[i]
    if row.length() == 0 {
      continue
    }
    row.sort()
    let uniq : Array[Int32] = [row[0]]
    for k = 1; k < row.length(); k = k + 1 {
      if row[k] != uniq[uniq.length() - 1] {
        uniq.push(row[k])
      }
    }
    nnz = nnz + uniq.length()
    // Eliminating vertex i forms a clique among its higher-numbered neighbours.
    let first = uniq[0]
    for k = 1; k < uniq.length(); k = k + 1 {
      upper[first].push(uniq[k])
    }
  }
  nnz
}

///|
fn arrow_matrix(n : Int32) -> @csr.Csr[Double] raise @err.SparseError {
  let coo : @coo.Coo[Double] = @coo.Coo::empty(n, n)
  for i = 0; i < n; i = i + 1 {
    coo.push(i, i, (n + 2).to_double())
  }
  for i = 1; i < n; i = i + 1 {
    coo.push(0, i, -1.0)
    coo.push(i, 0, -1.0)
  }
  coo.to_csr()
}

///|
test "amd handles empty, singleton, and 2x2 matrices" {
  let empty : @csr.Csr[Double] = @csr.Csr::new(0, 0, [0], [], [])
  debug_inspect(@reorder.approximate_minimum_degree(empty), content="[]")
  let single : @csr.Csr[Double] = @csr.Csr::new(1, 1, [0, 1], [0], [5.0])
  debug_inspect(@reorder.approximate_minimum_degree(single), content="[0]")
  let two : @csr.Csr[Double] = @csr.Csr::new(2, 2, [0, 2, 4], [0, 1, 0, 1], [
    2.0, -1.0, -1.0, 2.0,
  ])
  let p = @reorder.approximate_minimum_degree(two)
  inspect(@reorder.is_permutation(p, 2), content="true")
}

///|
test "amd eliminates fill-in on arrow matrix" {
  let n = 30
  let a = arrow_matrix(n)
  let natural_nnz = symbolic_chol_nnz(a)
  // Natural ordering fills the entire lower triangle: n*(n+1)/2 = 465.
  inspect(natural_nnz, content="465")
  let (ordered, perm) = @reorder.reorder_amd(a)
  inspect(@reorder.is_permutation(perm, n), content="true")
  // Hub vertex 0 must end up in the final two nodes (once only 1 spoke remains,
  // hub and spoke form a K2 clique with equal degree 1), yielding zero fill-in.
  inspect(perm[0] >= n - 2, content="true")
  let amd_nnz = symbolic_chol_nnz(ordered)
  // Only the diagonal (30) plus the 29 spokes = 59 entries: zero fill-in!
  inspect(amd_nnz, content="59")
}

///|
test "amd handles disconnected and asymmetric patterns" {
  let coo : @coo.Coo[Double] = @coo.Coo::empty(6, 6)
  for i = 0; i < 6; i = i + 1 {
    coo.push(i, i, 4.0)
  }
  // Component 1: directed path 0 -> 1 -> 2
  coo.push(0, 1, -1.0)
  coo.push(1, 2, -1.0)
  // Component 2: isolated node 3
  // Component 3: pair 4 -> 5
  coo.push(4, 5, -1.0)
  let a = coo.to_csr()
  let perm = @reorder.approximate_minimum_degree(a)
  inspect(@reorder.is_permutation(perm, 6), content="true")
}

///|
test "amd reduces Cholesky fill-in on 12x12 grid Laplacian" {
  let k = 12
  let n = k * k
  let edges : Array[(Int32, Int32)] = []
  for r = 0; r < k; r = r + 1 {
    for c = 0; c < k; c = c + 1 {
      let v = r * k + c
      if c + 1 < k {
        edges.push((v, v + 1))
      }
      if r + 1 < k {
        edges.push((v, v + k))
      }
    }
  }
  let lap = @graph.laplacian(@graph.adjacency_from_edges(n, edges))
  let nat_nnz = symbolic_chol_nnz(lap)
  let (ordered, perm) = @reorder.reorder_amd(lap)
  inspect(@reorder.is_permutation(perm, n), content="true")
  let amd_nnz = symbolic_chol_nnz(ordered)
  inspect(amd_nnz < nat_nnz, content="true")
  // Verify permutation preserves matrix-vector product: P A x = (P A P^T) (P x).
  let x : Array[Double] = Array::makei(n, i => (i + 1).to_double() * 0.25)
  let ax = lap.spmv(x)
  let pax = @reorder.permute_vec(ax, perm)
  let px = @reorder.permute_vec(x, perm)
  let apx = ordered.spmv(px)
  let mut max_diff = 0.0
  for i = 0; i < n; i = i + 1 {
    let d = Double::abs(pax[i] - apx[i])
    if d > max_diff {
      max_diff = d
    }
  }
  inspect(max_diff < 1.0e-12, content="true")
}

///|
test "permute_vec and unpermute_vec round-trip and reject invalid input" {
  let x = [10.0, 20.0, 30.0, 40.0]
  let perm = [2, 0, 3, 1]
  let y = @reorder.permute_vec(x, perm)
  debug_inspect(y, content="[20, 40, 10, 30]")
  let back = @reorder.unpermute_vec(y, perm)
  debug_inspect(back, content="[10, 20, 30, 40]")
  let mut failed_non_perm = false
  try {
    let _ = @reorder.permute_vec(x, [0, 0, 1, 2])
  } catch {
    @err.SparseError::DimensionMismatch(_) => failed_non_perm = true
    _ => ()
  }
  inspect(failed_non_perm, content="true")
  let mut failed_len = false
  try {
    let _ = @reorder.unpermute_vec(x, [0, 1, 2])
  } catch {
    @err.SparseError::DimensionMismatch(_) => failed_len = true
    _ => ()
  }
  inspect(failed_len, content="true")
}

///|
test "amd rejects non-square matrix" {
  let rect : @csr.Csr[Double] = @csr.Csr::new(2, 3, [0, 1, 2], [0, 2], [
    1.0, 2.0,
  ])
  let mut got = false
  try {
    let _ = @reorder.approximate_minimum_degree(rect)
  } catch {
    @err.SparseError::NotSquare(2, 3) => got = true
    _ => ()
  }
  inspect(got, content="true")
}
