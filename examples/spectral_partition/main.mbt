// Spectral graph partitioning using shift-and-invert Lanczos to compute
// the Fiedler eigenpair (second smallest eigenvalue/vector of the Laplacian).
//
// Run from the project root:
//   moon run examples/spectral_partition

///|
fn main raise {
  let cluster = 20
  let n = cluster * 2
  let edges : Array[(Int32, Int32)] = []
  // Two dense communities connected by only 3 bridge edges.
  for i = 0; i < cluster; i = i + 1 {
    for step = 1; step <= 4; step = step + 1 {
      let j = (i + step) % cluster
      edges.push((i, j))
      edges.push((cluster + i, cluster + j))
    }
  }
  edges.push((0, cluster))
  edges.push((5, cluster + 5))
  edges.push((12, cluster + 12))
  let adj = @graph.adjacency_from_edges(n, edges)
  let lap = @graph.laplacian(adj)
  println(
    "Spectral partitioning of a 2-community graph (\{n} vertices, nnz = \{lap.nnz()})",
  )
  let res = @eigen.lanczos_shift_invert(lap, -0.05, 3, max_iter=40, tol=1.0e-11)
  println(
    "  converged pairs : \{res.converged}/3 in \{res.iterations} iterations",
  )
  println("  lambda_1        : \{res.values[0]}  (res = \{res.residuals[0]})")
  println("  lambda_2 (Fiedler): \{res.values[1]}  (res = \{res.residuals[1]})")
  println("  lambda_3        : \{res.values[2]}  (res = \{res.residuals[2]})")
  let fv = res.vectors[1]
  let ref_pos = fv[0] >= 0.0
  let mut correct = 0
  for i = 0; i < cluster; i = i + 1 {
    if (fv[i] >= 0.0) == ref_pos {
      correct = correct + 1
    }
  }
  for i = cluster; i < n; i = i + 1 {
    if (fv[i] >= 0.0) != ref_pos {
      correct = correct + 1
    }
  }
  println("  community recovery: \{correct}/\{n}")
}
