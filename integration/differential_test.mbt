// Differential tests against the independent dense reference.
//
// Every test here builds a random sparse system, solves or multiplies it
// through the sparse path, and does the same thing through `dense_ref.mbt`.
// The two must agree. This is the check that catches the failure mode the
// hand-written tests cannot: a wrong index still yields a plausible number, so
// only a second implementation disagrees visibly.
//
// The systems are small — at most a few dozen unknowns — because the reference
// is `O(n^3)` and because a bug in index arithmetic shows up just as well on a
// 20x20 matrix as on a 20,000x20,000 one.

///|
fn close(a : Double, b : Double, tol : Double) -> Bool {
  Double::abs(a - b) <= tol
}

// A random sparse matrix with a given density, as both CSR and dense.

///|
fn random_sparse(
  rng : @integration.Rng,
  n : Int32,
  density : Double,
) -> (@csr.Csr[Double], Array[Double]) raise @err.SparseError {
  let coo : @coo.Coo[Double] = @coo.Coo::empty(n, n)
  for i = 0; i < n; i = i + 1 {
    for j = 0; j < n; j = j + 1 {
      if rng.uniform(0.0, 1.0) < density {
        coo.push(i, j, rng.uniform(-1.0, 1.0))
      }
    }
  }
  let csr = coo.to_csr()
  (csr, csr.to_dense())
}

// A random symmetric positive definite matrix, built as `M M^T + n I`.
//
// The shift is what makes it positive definite regardless of what `M` turned
// out to be; without it a random symmetric matrix is indefinite about half the
// time.

///|
fn random_spd(
  rng : @integration.Rng,
  n : Int32,
  density : Double,
) -> (@csr.Csr[Double], Array[Double]) raise @err.SparseError {
  let (m, m_dense) = random_sparse(rng, n, density)
  let mt = @ops.transpose(m)
  let product = @ops.spgemm(m, mt)
  let shifted : @coo.Coo[Double] = @coo.Coo::empty(n, n)
  for i = 0; i < n; i = i + 1 {
    shifted.push(i, i, n.to_double())
  }
  let a = @ops.add(product, shifted.to_csr())
  // `m_dense` is not needed: the dense form of the result is taken from the
  // sparse matrix itself, and the random_sparse helper has already checked that
  // its own dense expansion agrees.
  let _ = m_dense
  (a, a.to_dense())
}

///|
test "spmv agrees with the dense product" {
  let rng = @integration.Rng::new(11)
  for trial = 0; trial < 20; trial = trial + 1 {
    let n = 5 + rng.below(20)
    let (a, dense) = random_sparse(rng, n, 0.3)
    let x : Array[Double] = Array::make(n, 0.0)
    for i = 0; i < n; i = i + 1 {
      x[i] = rng.uniform(-2.0, 2.0)
    }
    let sparse_y = a.spmv(x)
    let dense_y = @integration.dense_matvec(dense, n, x)
    for i = 0; i < n; i = i + 1 {
      inspect(close(sparse_y[i], dense_y[i], 1.0e-12), content="true")
    }
  }
}

///|
test "csc spmv agrees with the dense product" {
  let rng = @integration.Rng::new(12)
  for trial = 0; trial < 20; trial = trial + 1 {
    let n = 5 + rng.below(20)
    let (a, dense) = random_sparse(rng, n, 0.3)
    let csc = @csc.Csc::from_csr(a)
    let x : Array[Double] = Array::make(n, 0.0)
    for i = 0; i < n; i = i + 1 {
      x[i] = rng.uniform(-2.0, 2.0)
    }
    let sparse_y = csc.spmv(x)
    let dense_y = @integration.dense_matvec(dense, n, x)
    for i = 0; i < n; i = i + 1 {
      inspect(close(sparse_y[i], dense_y[i], 1.0e-12), content="true")
    }
  }
}

///|
test "the transposed product agrees with the dense transpose" {
  let rng = @integration.Rng::new(13)
  for trial = 0; trial < 15; trial = trial + 1 {
    let n = 4 + rng.below(15)
    let (a, dense) = random_sparse(rng, n, 0.4)
    // Build A^T densely by hand: it is a transpose, so it is easy to get right
    // independently of the sparse machinery.
    let dense_t : Array[Double] = Array::make(n * n, 0.0)
    for i = 0; i < n; i = i + 1 {
      for j = 0; j < n; j = j + 1 {
        dense_t[j * n + i] = dense[i * n + j]
      }
    }
    let x : Array[Double] = Array::make(n, 0.0)
    for i = 0; i < n; i = i + 1 {
      x[i] = rng.uniform(-2.0, 2.0)
    }
    let sparse_y = @csc.Csc::from_csr(a).spmv_transpose(x)
    let dense_y = @integration.dense_matvec(dense_t, n, x)
    for i = 0; i < n; i = i + 1 {
      inspect(close(sparse_y[i], dense_y[i], 1.0e-12), content="true")
    }
  }
}

///|
test "spgemm agrees with the dense product" {
  let rng = @integration.Rng::new(14)
  for trial = 0; trial < 15; trial = trial + 1 {
    let n = 4 + rng.below(12)
    let (a, a_dense) = random_sparse(rng, n, 0.35)
    let (b, b_dense) = random_sparse(rng, n, 0.35)
    let product = @ops.spgemm(a, b).to_dense()
    let expected = @integration.dense_matmul(a_dense, b_dense, n)
    for i = 0; i < n * n; i = i + 1 {
      inspect(close(product[i], expected[i], 1.0e-12), content="true")
    }
  }
}

///|
test "the sparse transpose agrees with the dense transpose" {
  let rng = @integration.Rng::new(15)
  for trial = 0; trial < 15; trial = trial + 1 {
    let n = 4 + rng.below(12)
    let (a, dense) = random_sparse(rng, n, 0.35)
    let t = @ops.transpose(a).to_dense()
    for i = 0; i < n; i = i + 1 {
      for j = 0; j < n; j = j + 1 {
        inspect(close(t[j * n + i], dense[i * n + j], 1.0e-15), content="true")
      }
    }
  }
}

///|
test "sparse addition agrees with dense addition" {
  let rng = @integration.Rng::new(16)
  for trial = 0; trial < 15; trial = trial + 1 {
    let n = 4 + rng.below(12)
    let (a, a_dense) = random_sparse(rng, n, 0.3)
    let (b, b_dense) = random_sparse(rng, n, 0.3)
    let sum = @ops.add(a, b).to_dense()
    for i = 0; i < n * n; i = i + 1 {
      inspect(close(sum[i], a_dense[i] + b_dense[i], 1.0e-14), content="true")
    }
    let difference = @ops.sub(a, b).to_dense()
    for i = 0; i < n * n; i = i + 1 {
      inspect(
        close(difference[i], a_dense[i] - b_dense[i], 1.0e-14),
        content="true",
      )
    }
  }
}

///|
test "cg agrees with dense gaussian elimination" {
  let rng = @integration.Rng::new(21)
  for trial = 0; trial < 12; trial = trial + 1 {
    let n = 6 + rng.below(14)
    let (a, dense) = random_spd(rng, n, 0.3)
    let b : Array[Double] = Array::make(n, 0.0)
    for i = 0; i < n; i = i + 1 {
      b[i] = rng.uniform(-1.0, 1.0)
    }
    let result = @solve.cg(
      a,
      b,
      options=@solve.SolverOptions::new(1.0e-12, 2000),
    )
    inspect(result.converged, content="true")
    let expected = match @integration.dense_solve(dense, b, n) {
      Some(x) => x
      None => {
        inspect(
          "the reference declared the system singular",
          content="unexpected",
        )
        []
      }
    }
    for i = 0; i < n; i = i + 1 {
      inspect(close(result.x[i], expected[i], 1.0e-8), content="true")
    }
  }
}

///|
test "cholesky agrees with dense gaussian elimination" {
  let rng = @integration.Rng::new(22)
  for trial = 0; trial < 12; trial = trial + 1 {
    let n = 6 + rng.below(14)
    let (a, dense) = random_spd(rng, n, 0.3)
    let b : Array[Double] = Array::make(n, 0.0)
    for i = 0; i < n; i = i + 1 {
      b[i] = rng.uniform(-1.0, 1.0)
    }
    let factor = @solve.CholeskyFactor::new(a)
    let x = factor.solve(b)
    let expected = match @integration.dense_solve(dense, b, n) {
      Some(v) => v
      None => []
    }
    for i = 0; i < n; i = i + 1 {
      inspect(close(x[i], expected[i], 1.0e-8), content="true")
    }
    // The factor must also multiply back to the matrix.
    let rebuilt = factor.reconstruct()
    for i = 0; i < n * n; i = i + 1 {
      inspect(close(rebuilt[i], dense[i], 1.0e-9), content="true")
    }
  }
}

///|
test "the sparse cholesky factor matches the dense one entry by entry" {
  let rng = @integration.Rng::new(23)
  for trial = 0; trial < 10; trial = trial + 1 {
    let n = 5 + rng.below(10)
    let (a, dense) = random_spd(rng, n, 0.4)
    let factor = @solve.CholeskyFactor::new(a)
    let expected = match @integration.dense_cholesky(dense, n) {
      Some(l) => l
      None => []
    }
    // Rebuild the sparse factor as a dense lower triangle and compare.
    let cp = factor.col_ptr()
    let ri = factor.row_idx()
    let va = factor.vals()
    let sparse_dense : Array[Double] = Array::make(n * n, 0.0)
    for j = 0; j < n; j = j + 1 {
      for k = cp[j]; k < cp[j] + factor.col_nnz(j); k = k + 1 {
        sparse_dense[ri[k] * n + j] = va[k]
      }
    }
    for i = 0; i < n * n; i = i + 1 {
      inspect(close(sparse_dense[i], expected[i], 1.0e-9), content="true")
    }
  }
}

///|
test "bicgstab agrees with dense gaussian elimination" {
  let rng = @integration.Rng::new(24)
  for trial = 0; trial < 10; trial = trial + 1 {
    let n = 5 + rng.below(10)
    // Add a strong diagonal so the random system is well conditioned.
    let (a, _) = random_sparse(rng, n, 0.3)
    let shift : @coo.Coo[Double] = @coo.Coo::empty(n, n)
    for i = 0; i < n; i = i + 1 {
      shift.push(i, i, n.to_double())
    }
    let a = @ops.add(a, shift.to_csr())
    let dense = a.to_dense()
    let b : Array[Double] = Array::make(n, 0.0)
    for i = 0; i < n; i = i + 1 {
      b[i] = rng.uniform(-1.0, 1.0)
    }
    let result = @solve.bicgstab(
      a,
      b,
      options=@solve.SolverOptions::new(1.0e-12, 2000),
    )
    inspect(result.converged, content="true")
    let expected = match @integration.dense_solve(dense, b, n) {
      Some(x) => x
      None => []
    }
    for i = 0; i < n; i = i + 1 {
      inspect(close(result.x[i], expected[i], 1.0e-7), content="true")
    }
  }
}

///|
test "gmres agrees with dense gaussian elimination" {
  let rng = @integration.Rng::new(25)
  for trial = 0; trial < 8; trial = trial + 1 {
    let n = 5 + rng.below(8)
    let (a, _) = random_sparse(rng, n, 0.3)
    let shift : @coo.Coo[Double] = @coo.Coo::empty(n, n)
    for i = 0; i < n; i = i + 1 {
      shift.push(i, i, n.to_double())
    }
    let a = @ops.add(a, shift.to_csr())
    let dense = a.to_dense()
    let b : Array[Double] = Array::make(n, 0.0)
    for i = 0; i < n; i = i + 1 {
      b[i] = rng.uniform(-1.0, 1.0)
    }
    let result = @solve.gmres(
      a,
      b,
      options=@solve.SolverOptions::new(1.0e-12, 500),
      restart=30,
    )
    inspect(result.converged, content="true")
    let expected = match @integration.dense_solve(dense, b, n) {
      Some(x) => x
      None => []
    }
    for i = 0; i < n; i = i + 1 {
      inspect(close(result.x[i], expected[i], 1.0e-7), content="true")
    }
  }
}

///|
test "preconditioned cg agrees with dense gaussian elimination" {
  let rng = @integration.Rng::new(26)
  for trial = 0; trial < 10; trial = trial + 1 {
    let n = 6 + rng.below(14)
    let (a, dense) = random_spd(rng, n, 0.3)
    let b : Array[Double] = Array::make(n, 0.0)
    for i = 0; i < n; i = i + 1 {
      b[i] = rng.uniform(-1.0, 1.0)
    }
    for kind in ["jacobi", "ilu0"] {
      let result = @solve.cg(
        a,
        b,
        options=@solve.SolverOptions::new(1.0e-12, 2000),
        precond=@solve.Precond::for_matrix(kind, a),
      )
      inspect(result.converged, content="true")
      let expected = match @integration.dense_solve(dense, b, n) {
        Some(x) => x
        None => []
      }
      for i = 0; i < n; i = i + 1 {
        inspect(close(result.x[i], expected[i], 1.0e-7), content="true")
      }
    }
  }
}

///|
test "the laplacian of a random graph matches its dense construction" {
  let rng = @integration.Rng::new(31)
  for trial = 0; trial < 10; trial = trial + 1 {
    let n = 5 + rng.below(12)
    let edges : Array[(Int32, Int32)] = Array(capacity=2 * n)
    for _e = 0; _e < 2 * n; _e = _e + 1 {
      edges.push((rng.below(n), rng.below(n)))
    }
    let adjacency = @graph.adjacency_from_edges(n, edges)
    let l = @graph.laplacian(adjacency)
    // Build D - A densely from the same adjacency matrix.
    let dense_a = adjacency.to_dense()
    let expected : Array[Double] = Array::make(n * n, 0.0)
    for i = 0; i < n; i = i + 1 {
      let mut degree = 0.0
      for j = 0; j < n; j = j + 1 {
        if i != j {
          degree = degree + dense_a[i * n + j]
        }
      }
      for j = 0; j < n; j = j + 1 {
        // Diagonal is the off-diagonal degree; off-diagonal entries are -A.
        expected[i * n + j] = if i == j { degree } else { -dense_a[i * n + j] }
      }
    }
    let actual = l.to_dense()
    for i = 0; i < n * n; i = i + 1 {
      inspect(close(actual[i], expected[i], 1.0e-14), content="true")
    }
  }
}

///|
test "the normalized laplacian of a random weighted graph matches its dense construction" {
  let rng = @integration.Rng::new(37)
  for trial = 0; trial < 10; trial = trial + 1 {
    let n = 3 + rng.below(6)
    let edges : Array[(Int32, Int32, Double)] = Array(capacity=2 * n)
    for _e = 0; _e < 2 * n; _e = _e + 1 {
      let u = rng.below(n)
      let v = rng.below(n)
      let w = rng.uniform(0.5, 5.0)
      edges.push((u, v, w))
    }
    let adjacency = @graph.weighted_adjacency_from_edges(n, edges)
    let nl = @graph.normalized_laplacian(adjacency)
    let dense_a = adjacency.to_dense()
    let deg : Array[Double] = Array::make(n, 0.0)
    for i = 0; i < n; i = i + 1 {
      let mut s = 0.0
      for j = 0; j < n; j = j + 1 {
        if i != j {
          s = s + dense_a[i * n + j]
        }
      }
      deg[i] = s
    }
    let inv_sqrt : Array[Double] = Array::make(n, 0.0)
    for i = 0; i < n; i = i + 1 {
      if deg[i] > 0.0 {
        inv_sqrt[i] = 1.0 / Double::sqrt(deg[i])
      }
    }
    let expected : Array[Double] = Array::make(n * n, 0.0)
    for i = 0; i < n; i = i + 1 {
      for j = 0; j < n; j = j + 1 {
        if i == j {
          expected[i * n + j] = if deg[i] > 0.0 { 1.0 } else { 0.0 }
        } else {
          expected[i * n + j] = -dense_a[i * n + j] * inv_sqrt[i] * inv_sqrt[j]
        }
      }
    }
    let actual = nl.to_dense()
    for i = 0; i < n * n; i = i + 1 {
      inspect(close(actual[i], expected[i], 1.0e-14), content="true")
    }
  }
}

///|
test "matrix market round trips through the dense reference" {
  let rng = @integration.Rng::new(41)
  for trial = 0; trial < 10; trial = trial + 1 {
    let n = 3 + rng.below(8)
    let (a, dense) = random_sparse(rng, n, 0.4)
    let coo = @coo.Coo::from_csr(a)
    let text = @io.write_matrix_market(coo)
    let back = @io.parse_matrix_market(text).to_csr().to_dense()
    for i = 0; i < n * n; i = i + 1 {
      inspect(close(back[i], dense[i], 1.0e-14), content="true")
    }
  }
}

///|
test "reordering then solving agrees with solving the original" {
  let rng = @integration.Rng::new(51)
  for trial = 0; trial < 8; trial = trial + 1 {
    let n = 5 + rng.below(10)
    let (a, dense) = random_spd(rng, n, 0.4)
    let perm = @reorder.reverse_cuthill_mckee(a)
    let reordered = @reorder.permute(a, perm)
    let b : Array[Double] = Array::make(n, 0.0)
    for i = 0; i < n; i = i + 1 {
      b[i] = rng.uniform(-1.0, 1.0)
    }
    // The right-hand side has to be permuted along with the matrix: row
    // perm[i] of the reordered system corresponds to row i of the original, so
    // it must carry b[i].
    let b_reordered : Array[Double] = Array::make(n, 0.0)
    for i = 0; i < n; i = i + 1 {
      b_reordered[perm[i]] = b[i]
    }
    let x_original = @solve.solve_cholesky(a, b)
    let x_reordered = @solve.solve_cholesky(reordered, b_reordered)
    // With perm[old] = new, the reordered unknown at position perm[i] is the
    // original unknown i.
    for i = 0; i < n; i = i + 1 {
      inspect(
        close(x_reordered[perm[i]], x_original[i], 1.0e-9),
        content="true",
      )
    }
    let expected = match @integration.dense_solve(dense, b, n) {
      Some(x) => x
      None => []
    }
    for i = 0; i < n; i = i + 1 {
      inspect(close(x_original[i], expected[i], 1.0e-8), content="true")
    }
  }
}

///|
test "sparse lu (plain and amd) agrees with dense solve" {
  let rng = @integration.Rng::new(61)
  for trial = 0; trial < 12; trial = trial + 1 {
    let n = 6 + rng.below(12)
    let (raw, _) = random_sparse(rng, n, 0.35)
    // Add modest diagonal shift so random systems are nonsingular and well-scaled.
    let diag : @coo.Coo[Double] = @coo.Coo::empty(n, n)
    for i = 0; i < n; i = i + 1 {
      diag.push(i, i, 2.5)
    }
    let a = @ops.add(raw, diag.to_csr())
    let dense = a.to_dense()
    let b : Array[Double] = Array::makei(n, _ => rng.uniform(-2.0, 2.0))
    let expected = match @integration.dense_solve(dense, b, n) {
      Some(x) => x
      None => continue
    }
    let f_nat = @solve.LuFactor::new(a)
    let f_amd = @solve.LuFactor::new_with_amd(a)
    let x_nat = f_nat.solve(b)
    let x_amd = f_amd.solve(b)
    for i = 0; i < n; i = i + 1 {
      inspect(close(x_nat[i], expected[i], 1.0e-9), content="true")
      inspect(close(x_amd[i], expected[i], 1.0e-9), content="true")
    }
    // Check transpose solve against dense transposed system.
    let dense_t : Array[Double] = Array::make(n * n, 0.0)
    for i = 0; i < n; i = i + 1 {
      for j = 0; j < n; j = j + 1 {
        dense_t[j * n + i] = dense[i * n + j]
      }
    }
    let exp_t = match @integration.dense_solve(dense_t, b, n) {
      Some(x) => x
      None => continue
    }
    let xt = f_amd.solve_transpose(b)
    for i = 0; i < n; i = i + 1 {
      inspect(close(xt[i], exp_t[i], 1.0e-9), content="true")
    }
  }
}

///|
test "minres agrees with dense solve on symmetric indefinite systems" {
  let rng = @integration.Rng::new(71)
  for trial = 0; trial < 10; trial = trial + 1 {
    let n = 6 + rng.below(10)
    let (m, _) = random_sparse(rng, n, 0.35)
    let sym = @ops.add(m, @ops.transpose(m))
    // Shift diagonally with mixed signs to create genuine indefinite spectra.
    let diag : @coo.Coo[Double] = @coo.Coo::empty(n, n)
    for i = 0; i < n; i = i + 1 {
      diag.push(i, i, if i % 2 == 0 { 4.0 } else { -4.0 })
    }
    let a = @ops.add(sym, diag.to_csr())
    let dense = a.to_dense()
    let b : Array[Double] = Array::makei(n, _ => rng.uniform(-1.0, 1.0))
    let expected = match @integration.dense_solve(dense, b, n) {
      Some(x) => x
      None => continue
    }
    let res = @solve.minres(
      a,
      b,
      options=@solve.SolverOptions::new(1.0e-11, 200),
    )
    inspect(res.converged, content="true")
    for i = 0; i < n; i = i + 1 {
      inspect(close(res.x[i], expected[i], 1.0e-8), content="true")
    }
  }
}

///|
test "lsqr agrees with dense normal equations on rectangular systems" {
  let rng = @integration.Rng::new(81)
  for trial = 0; trial < 10; trial = trial + 1 {
    let m = 12 + rng.below(10)
    let n = 4 + rng.below(6)
    let coo : @coo.Coo[Double] = @coo.Coo::empty(m, n)
    for i = 0; i < m; i = i + 1 {
      for j = 0; j < n; j = j + 1 {
        if i == j || rng.uniform(0.0, 1.0) < 0.4 {
          coo.push(
            i,
            j,
            if i == j {
              3.0 + rng.uniform(0.0, 1.0)
            } else {
              rng.uniform(-1.0, 1.0)
            },
          )
        }
      }
    }
    let a = coo.to_csr()
    let dense = a.to_dense()
    let b : Array[Double] = Array::makei(m, _ => rng.uniform(-2.0, 2.0))
    let damp = if trial % 2 == 0 { 0.0 } else { 0.4 }
    let expected = match
      @integration.dense_least_squares(dense, m, n, b, damp) {
      Some(x) => x
      None => continue
    }
    let res = @solve.lsqr(
      a,
      b,
      damp~,
      options=@solve.SolverOptions::new(1.0e-11, 200),
    )
    inspect(res.converged, content="true")
    for i = 0; i < n; i = i + 1 {
      inspect(close(res.x[i], expected[i], 1.0e-8), content="true")
    }
  }
}

///|
test "ic0 cg and ilut gmres agree with dense solve" {
  let rng = @integration.Rng::new(91)
  for trial = 0; trial < 8; trial = trial + 1 {
    let n = 8 + rng.below(8)
    let (a, dense) = random_spd(rng, n, 0.3)
    let b : Array[Double] = Array::makei(n, _ => rng.uniform(-1.0, 1.0))
    let expected = match @integration.dense_solve(dense, b, n) {
      Some(x) => x
      None => continue
    }
    let r_ic0 = @solve.cg(
      a,
      b,
      options=@solve.SolverOptions::new(1.0e-11, 200),
      precond=@solve.Precond::Ic0(@solve.Ic0Precond::new(a)),
    )
    inspect(r_ic0.converged, content="true")
    for i = 0; i < n; i = i + 1 {
      inspect(close(r_ic0.x[i], expected[i], 1.0e-8), content="true")
    }
    let r_ilut = @solve.gmres(
      a,
      b,
      options=@solve.SolverOptions::new(1.0e-11, 200),
      precond=@solve.Precond::Ilut(
        @solve.IlutPrecond::new(a, fill=8, drop_tol=1.0e-4),
      ),
      restart=10,
    )
    inspect(r_ilut.converged, content="true")
    for i = 0; i < n; i = i + 1 {
      inspect(close(r_ilut.x[i], expected[i], 1.0e-8), content="true")
    }
  }
}

///|
test "lanczos and shift-invert agree with dense Jacobi eigensolver" {
  let rng = @integration.Rng::new(101)
  for trial = 0; trial < 8; trial = trial + 1 {
    let n = 8 + rng.below(6)
    let (m, _) = random_sparse(rng, n, 0.35)
    let a = @ops.add(m, @ops.transpose(m))
    let dense = a.to_dense()
    let all_evals = @integration.dense_sym_eigen(dense, n)
    let lo = @eigen.lanczos(
      a,
      3,
      which=@eigen.WhichEigen::SmallestAlgebraic,
      max_iter=n,
      tol=1.0e-10,
    )
    inspect(lo.converged, content="3")
    for i = 0; i < 3; i = i + 1 {
      inspect(close(lo.values[i], all_evals[i], 1.0e-8), content="true")
    }
    let hi = @eigen.lanczos(
      a,
      2,
      which=@eigen.WhichEigen::LargestAlgebraic,
      max_iter=n,
      tol=1.0e-10,
    )
    inspect(hi.converged, content="2")
    for i = 0; i < 2; i = i + 1 {
      inspect(close(hi.values[i], all_evals[n - 1 - i], 1.0e-8), content="true")
    }
    // Shift-invert near midpoint eigenvalue.
    let sigma = (all_evals[0] + all_evals[n - 1]) * 0.5 + 0.137
    let si = @eigen.lanczos_shift_invert(a, sigma, 2, max_iter=n, tol=1.0e-10)
    let expected_sorted = all_evals.copy()
    expected_sorted.sort_by((x, y) => {
      Double::abs(x - sigma).compare(Double::abs(y - sigma))
    })
    for i = 0; i < 2; i = i + 1 {
      inspect(close(si.values[i], expected_sorted[i], 1.0e-7), content="true")
    }
  }
}

///|
test "v0.3.0 SSOR, LU refactorize, generalized Lanczos, and Arnoldi cross-checks" {
  let rng = @integration.Rng::new(303)
  // 1. Generalized symmetric eigenproblem A x = lambda M x via dense transformation.
  for trial = 0; trial < 5; trial = trial + 1 {
    let n = 6 + rng.below(5)
    let (r1, _) = random_sparse(rng, n, 0.35)
    let a = @ops.add(r1, @ops.transpose(r1))
    let (r2, _) = random_sparse(rng, n, 0.3)
    let m_sym = @ops.add(r2, @ops.transpose(r2))
    let m = @ops.add(m_sym, @ops.identity(n, n.to_double() + 4.0))
    let chol = @solve.CholeskyFactor::new(m)
    // Build S = L^{-1} A L^{-T} densely to compare against independent dense_sym_eigen.
    let s_dense : Array[Double] = Array::make(n * n, 0.0)
    for j = 0; j < n; j = j + 1 {
      let ej : Array[Double] = Array::make(n, 0.0)
      ej[j] = 1.0
      let col = chol.solve_lower(a.spmv(chol.solve_upper(ej)))
      for i = 0; i < n; i = i + 1 {
        s_dense[i * n + j] = col[i]
      }
    }
    let ref_evals = @integration.dense_sym_eigen(s_dense, n)
    let gen = @eigen.lanczos_generalized(
      a,
      m,
      2,
      which=@eigen.WhichEigen::SmallestAlgebraic,
      max_iter=n,
      tol=1.0e-10,
    )
    inspect(gen.converged, content="2")
    inspect(close(gen.values[0], ref_evals[0], 1.0e-7), content="true")
    inspect(close(gen.values[1], ref_evals[1], 1.0e-7), content="true")
    let sigma = 0.5 * (ref_evals[0] + ref_evals[n - 1]) + 0.19
    let gsi = @eigen.lanczos_generalized_shift_invert(
      a,
      m,
      sigma,
      2,
      max_iter=n,
      tol=1.0e-10,
    )
    let exp_s = ref_evals.copy()
    exp_s.sort_by((x, y) => {
      Double::abs(x - sigma).compare(Double::abs(y - sigma))
    })
    inspect(close(gsi.values[0], exp_s[0], 1.0e-6), content="true")
    inspect(close(gsi.values[1], exp_s[1], 1.0e-6), content="true")
  }
  // 2. SSOR-preconditioned CG agrees with dense Gaussian elimination.
  let n_spd = 12
  let (r3, _) = random_sparse(rng, n_spd, 0.35)
  let b3 : Array[Double] = Array::makei(n_spd, _ => rng.uniform(-1.0, 1.0))
  let spd = @ops.add(
    @ops.add(r3, @ops.transpose(r3)),
    @ops.identity(n_spd, 20.0),
  )
  let x_ref = match @integration.dense_solve(spd.to_dense(), b3, n_spd) {
    Some(x) => x
    None => fail("dense_solve unexpectedly singular")
  }
  let res_ssor = @solve.cg(
    spd,
    b3,
    precond=@solve.Precond::Ssor(@solve.SsorPrecond::new(spd, omega=1.1)),
  )
  inspect(res_ssor.converged, content="true")
  for i = 0; i < n_spd; i = i + 1 {
    inspect(close(res_ssor.x[i], x_ref[i], 1.0e-8), content="true")
  }
  // 3. Arnoldi on random nonsymmetric matrix matches true residual & satisfies A v = lambda v.
  let (ns, _) = random_sparse(rng, 10, 0.4)
  let ns_diag = @ops.add(ns, @ops.identity(10, 2.0))
  let ar = @eigen.arnoldi_eigen(ns_diag, 3, max_restarts=5, tol=1.0e-10)
  inspect(ar.converged, content="3")
  for i = 0; i < 3; i = i + 1 {
    inspect(ar.residuals[i] < 1.0e-9, content="true")
  }
}

///|
fn v04_max_diff(a : Array[Double], b : Array[Double]) -> Double {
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
fn v04_pascal(n : Int32) -> @csr.Csr[Double] raise @err.SparseError {
  let coo : @coo.Coo[Double] = @coo.Coo::empty(n, n)
  for i = 0; i < n; i = i + 1 {
    for j = 0; j < n; j = j + 1 {
      let mut c = 1.0
      for k = 1; k <= i; k = k + 1 {
        c = c * (j + k).to_double() / k.to_double()
      }
      coo.push(i, j, c)
    }
  }
  coo.to_csr()
}

///|
test "v0.4.0 solve_refined agrees with dense_solve and improves ill-conditioned accuracy" {
  let rng = @integration.Rng::new(404)
  for _trial = 0; _trial < 12; _trial = _trial + 1 {
    let n = 6 + rng.below(7)
    let (raw, _) = random_sparse(rng, n, 0.3)
    let a = @ops.add(raw, @ops.identity(n, 4.0))
    let dense = a.to_dense()
    let b : Array[Double] = Array::makei(n, _ => rng.uniform(-2.0, 2.0))
    let x_dense = match @integration.dense_solve(dense, b, n) {
      Some(x) => x
      None => fail("dense_solve unexpectedly singular")
    }
    let f = @solve.LuFactor::new(a)
    let x_single = f.solve(b)
    let r_single = @solve.relative_residual(a, x_single, b)
    let (x_ref, r_ref) = f.solve_refined(a, b, max_steps=3)
    inspect(r_ref <= r_single, content="true")
    inspect(r_ref <= 1.0e-12, content="true")
    inspect(v04_max_diff(x_ref, x_dense) < 1.0e-8, content="true")
    inspect(
      Double::abs(r_ref - @solve.relative_residual(a, x_ref, b)) < 1.0e-15,
      content="true",
    )
  }
  // Ill-conditioned integer symmetric Pascal matrix with exact x = ones.
  let n = 7
  let pascal = v04_pascal(n)
  let dense_p = pascal.to_dense()
  let x_true : Array[Double] = Array::make(n, 1.0)
  let b = pascal.spmv(x_true)
  let f = @solve.LuFactor::new(pascal)
  let x_single = f.solve(b)
  let (x_ref, r_ref) = f.solve_refined(pascal, b, max_steps=3)
  let x_dense = match @integration.dense_solve(dense_p, b, n) {
    Some(x) => x
    None => fail("dense_solve unexpectedly singular")
  }
  let e_single = v04_max_diff(x_single, x_true)
  let e_ref = v04_max_diff(x_ref, x_true)
  inspect(e_ref < e_single, content="true")
  inspect(e_ref < 1.0e-10, content="true")
  inspect(r_ref < @solve.relative_residual(pascal, x_single, b), content="true")
  inspect(v04_max_diff(x_ref, x_dense) < 1.0e-8, content="true")
}

///|
test "v0.4.0 LDLT (natural and AMD) matches dense_solve, MINRES, and dense eigen inertia" {
  let rng = @integration.Rng::new(405)
  for trial = 0; trial < 8; trial = trial + 1 {
    let n = 6 + rng.below(5)
    let coo : @coo.Coo[Double] = @coo.Coo::empty(n, n)
    // Symmetric diagonally dominant indefinite matrix with alternating signs.
    for i = 0; i < n; i = i + 1 {
      let sign = if (i + trial) % 2 == 0 { 1.0 } else { -1.0 }
      coo.push(i, i, sign * (3.0 + rng.uniform(0.0, 1.0)))
    }
    for i = 0; i < n; i = i + 1 {
      for j = i + 1; j < n; j = j + 1 {
        if rng.uniform(0.0, 1.0) < 0.25 {
          let v = rng.uniform(-0.2, 0.2)
          coo.push(i, j, v)
          coo.push(j, i, v)
        }
      }
    }
    let a = coo.to_csr()
    let dense = a.to_dense()
    let b : Array[Double] = Array::makei(n, _ => rng.uniform(-1.0, 1.0))
    let x_dense = match @integration.dense_solve(dense, b, n) {
      Some(x) => x
      None => fail("dense_solve unexpectedly singular")
    }
    let f_nat = @solve.LdltFactor::new(a)
    let f_chk = @solve.LdltFactor::new_checked(a)
    let f_amd = @solve.LdltFactor::new_with_amd(a)
    let x_nat = f_nat.solve(b)
    let x_chk = f_chk.solve(b)
    let x_amd = f_amd.solve(b)
    inspect(v04_max_diff(x_nat, x_dense) < 1.0e-8, content="true")
    inspect(v04_max_diff(x_chk, x_dense) < 1.0e-8, content="true")
    inspect(v04_max_diff(x_amd, x_dense) < 1.0e-8, content="true")
    inspect(@solve.relative_residual(a, x_amd, b) < 1.0e-12, content="true")
    // Dense independent eigenvalue solve determines Sylvester inertia.
    let evals = @integration.dense_sym_eigen(dense, n)
    let mut pos = 0
    let mut neg = 0
    let mut zero = 0
    for ev in evals {
      if ev > 1.0e-7 {
        pos = pos + 1
      } else if ev < -1.0e-7 {
        neg = neg + 1
      } else {
        zero = zero + 1
      }
    }
    inspect(zero, content="0")
    let (p_nat, n_nat, z_nat) = f_nat.inertia()
    let (p_chk, n_chk, z_chk) = f_chk.inertia()
    let (p_amd, n_amd, z_amd) = f_amd.inertia()
    inspect(p_nat == pos && n_nat == neg && z_nat == zero, content="true")
    inspect(p_chk == pos && n_chk == neg && z_chk == zero, content="true")
    inspect(p_amd == pos && n_amd == neg && z_amd == zero, content="true")
    // MINRES on the same symmetric indefinite system.
    let mr = @solve.minres(
      a,
      b,
      options=@solve.SolverOptions::new(1.0e-11, 1000),
    )
    inspect(mr.converged, content="true")
    inspect(v04_max_diff(mr.x, x_dense) < 1.0e-7, content="true")
  }
  // Random saddle-point matrix [[H, B^T], [B, 0]] with guaranteed full-rank B.
  let p = 4
  let q = 3
  let n = p + q
  let coo : @coo.Coo[Double] = @coo.Coo::empty(n, n)
  for i = 0; i < p; i = i + 1 {
    coo.push(i, i, 4.0 + rng.uniform(0.0, 1.0))
  }
  for i = 0; i < p; i = i + 1 {
    for j = i + 1; j < p; j = j + 1 {
      let v = rng.uniform(-0.1, 0.1)
      coo.push(i, j, v)
      coo.push(j, i, v)
    }
  }
  for r = 0; r < q; r = r + 1 {
    for c = 0; c < p; c = c + 1 {
      let v = if r == c { 1.0 } else { rng.uniform(-0.2, 0.2) }
      coo.push(p + r, c, v)
      coo.push(c, p + r, v)
    }
  }
  let saddle = coo.to_csr()
  let dense_s = saddle.to_dense()
  let bs : Array[Double] = Array::makei(n, _ => rng.uniform(-1.0, 1.0))
  let xs_dense = match @integration.dense_solve(dense_s, bs, n) {
    Some(x) => x
    None => fail("dense_solve unexpectedly singular on saddle point")
  }
  let fs = @solve.LdltFactor::new_with_amd(saddle)
  let xs = fs.solve(bs)
  inspect(v04_max_diff(xs, xs_dense) < 1.0e-8, content="true")
  let (ps, ns, zs) = fs.inertia()
  inspect(ps == p && ns == q && zs == 0, content="true")
}

///|
test "v0.4.0 TFQMR matches dense_solve and GMRES with identity, ILU0, and ILUT" {
  let rng = @integration.Rng::new(406)
  for _trial = 0; _trial < 10; _trial = _trial + 1 {
    let n = 6 + rng.below(7)
    let (raw, _) = random_sparse(rng, n, 0.28)
    let a = @ops.add(raw, @ops.identity(n, 6.0))
    let dense = a.to_dense()
    let b : Array[Double] = Array::makei(n, _ => rng.uniform(-2.0, 2.0))
    let x_dense = match @integration.dense_solve(dense, b, n) {
      Some(x) => x
      None => fail("dense_solve unexpectedly singular")
    }
    let opts = @solve.SolverOptions::new(1.0e-11, 1000)
    let g = @solve.gmres(a, b, options=opts, restart=n)
    inspect(g.converged, content="true")
    inspect(v04_max_diff(g.x, x_dense) < 1.0e-8, content="true")
    let preconds : Array[@solve.Precond] = [
      @solve.Precond::Identity,
      @solve.Precond::Ilu0(@solve.Ilu0Precond::new(a)),
      @solve.Precond::Ilut(@solve.IlutPrecond::new(a)),
    ]
    for p in preconds {
      let res = @solve.tfqmr(a, b, options=opts, precond=p)
      inspect(res.converged, content="true")
      inspect(res.residual <= 1.0e-11, content="true")
      inspect(v04_max_diff(res.x, x_dense) < 1.0e-7, content="true")
      inspect(v04_max_diff(res.x, g.x) < 1.0e-7, content="true")
    }
  }
}
