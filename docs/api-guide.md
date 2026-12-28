# API selection guide

A task-oriented map from "what are you trying to solve" to the right
`sparse-linalg` routine. All snippets use the public API with the same module
aliases as the examples (`@coo`, `@csr`, `@solve`, `@eigen`, `@reorder`,
`@err`) and follow `moonc >= 1.0.0-rc3` syntax (including `#derive(...)`
before type declarations in user-defined types).

## 1. Assemble and store

| Task | API |
|---|---|
| Build from `(row, col, value)` triples, duplicates summed | `@coo.Coo::empty(rows, cols)` + `push(row, col, value)` + `to_csr()` / `to_csc()` |
| Row-wise storage and `y = A x` | `@csr.Csr` (`spmv`, `spmv_add`, `diagonal`, `is_symmetric`, `to_dense`) |
| Column-wise storage and `y = A^T x` | `@csc.Csc` (`spmv_transpose`, `O(nnz)` conversions) |
| Sparse products, transpose, add/sub | `@ops` (`spmm`, `spgemm`, `transpose`, `add`, `sub`, `identity`) |
| Generic scalar / semiring | `@ops.spgemm` over `Double`, `Float`, `Int64`, `@semiring.BoolSemiring`, `@semiring.MinPlus` |
| Matrix Market text | `@io.parse_matrix_market_full(text)` / `@io.write_matrix_market(...)` |
| Graphs and PageRank | `@graph.adjacency_from_edges`, `laplacian`, `connected_components`, `page_rank` |

```moonbit
let a : @coo.Coo[Double] = @coo.Coo::empty(3, 3)
a.push(0, 0, 2.0)
a.push(1, 1, 3.0)
a.push(2, 2, 4.0)
a.push(0, 1, -1.0)
a.push(1, 0, -1.0)
let csr = a.to_csr()
let y = csr.spmv([1.0, 1.0, 1.0])
```

## 2. Linear systems

### 2.1 Direct solvers

| Matrix class | API | Extra capabilities |
|---|---|---|
| Symmetric positive definite | `@solve.CholeskyFactor::new_checked(a)` (validates symmetry) or `new(a)` | `solve`, `solve_lower`, `solve_upper`, `log_determinant`, `nnz`, `reconstruct` |
| Symmetric indefinite / saddle point | `@solve.LdltFactor::new_with_amd(a)` (or `new`, `new_checked` for symmetry) | `solve`, `solve_multi`, `inertia() -> (pos, neg, zero)`, `log_abs_determinant() -> (log|det|, sign)`, `nnz` |
| General nonsymmetric square | `@solve.LuFactor::new_with_amd(a, pivot_tol~)` (or `new`) | `solve`, `solve_transpose`, `solve_multi`, `refactorize(a2, pivot_tol~)` reusing the AMD ordering, `log_abs_determinant()`, `solve_refined(a, b, max_steps~, tol~)` |

`LuFactor::solve_refined` performs iterative refinement using the existing
factorization and the compensated residual `relative_residual`: starting from
`self.solve(b)`, it solves `A dx = r`, accepts `x + dx` only when the true
relative residual strictly decreases, and attempts at least one step whenever
`max_steps > 0` (default `3`, `tol = 1e-14`). It returns
`(best_x, best_relative_residual)`. On an ill-conditioned signed Pascal system
it improves the solution error from `1.7e-10` to `0`.

```moonbit
let chol = @solve.CholeskyFactor::new_checked(a)
let x = chol.solve(b)
println(chol.log_determinant())

let ldlt = @solve.LdltFactor::new_with_amd(saddle)
let xs = ldlt.solve(bs)
let (pos, neg, zero) = ldlt.inertia()

let lu = @solve.LuFactor::new_with_amd(csr)
let xlu = lu.solve(b)
let (xr, rel) = lu.solve_refined(csr, b, max_steps=5)
```

### 2.2 Iterative Krylov solvers

All solvers take `options~ : SolverOptions = SolverOptions::new(tol, max_iter)`
(defaults: `tol = 1e-10`, `max_iter = 1000`), `precond~ : Precond`, and
`initial~ : Array[Double]?` (warm start). They return `SolveResult` with
`x`, `iterations`, `residual` (compensated relative residual), and `converged`
reported separately from the iteration budget.

| Matrix class | Solver | Preconditioner requirements |
|---|---|---|
| SPD | `@solve.cg(a, b, ...)` | SPD preconditioner (`Identity`, `Jacobi`, `Ic0`, `Ssor`); non-positive `p^T A p` raises `UnsupportedMatrix` |
| Symmetric indefinite | `@solve.minres(a, b, ...)` | Requires symmetric `a` and SPD preconditioner; rejects `Ilu0`/`Ilut` |
| General square | `@solve.bicgstab(a, b, ...)`, `@solve.gmres(a, b, restart~, ...)`, `@solve.tfqmr(a, b, ...)` | Any `Precond`; GMRES is restarted right-preconditioned with Givens rotations; TFQMR is transpose-free (Freund 1993 / Saad Alg. 7.8) |
| Rectangular least squares / Tikhonov | `@solve.lsqr(a, b, damp~, ...)` | `A x = b` in the least-squares sense, with optional `damp`; verifies residual or normal-equation gradient |

`tfqmr` applies extreme-scale normalization (up-scaling subnormal systems,
down-scaling huge systems when no nonzero entry would underflow) and checks
candidates with the compensated true relative residual before declaring
convergence.

```moonbit
let opts = @solve.SolverOptions::new(1.0e-10, 1000)
let pc = @solve.Precond::for_matrix("ilu0", csr)

let r_cg = @solve.cg(spd, b, options=opts)
let r_min = @solve.minres(saddle, bs, options=opts)
let r_bi = @solve.bicgstab(csr, b, options=opts, precond=pc)
let r_gm = @solve.gmres(csr, b, options=opts, precond=pc)
let r_tf = @solve.tfqmr(csr, b, options=opts, precond=pc)
let r_ls = @solve.lsqr(rect, brhs, options=opts, damp=0.5)

// Warm start from a previous solution:
let r_warm = @solve.cg(spd, b, options=opts, initial=Some(previous_x))
```

### 2.3 Preconditioner selection

| Preconditioner | Constructor / enum | Use when |
|---|---|---|
| Identity | `@solve.Precond::Identity` (`"identity"`) | Baseline or easy problems |
| Jacobi | `@solve.JacobiPrecond::new(a)` / `@solve.Precond::Jacobi` (`"jacobi"`) | Cheap diagonal scaling; requires finite nonzero diagonal with representable reciprocals |
| ILU(0) | `@solve.Ilu0Precond::new(a)` / `@solve.Precond::Ilu0` (`"ilu0"`) | General sparse nonsymmetric matrices; keeps the sparsity pattern |
| IC(0) | `@solve.Ic0Precond::new(a, shift~)` / `@solve.Precond::Ic0` (`"ic0"`) | SPD matrices; optional diagonal shift for robustness; SPD on SPD inputs |
| ILUT(p, tau) | `@solve.IlutPrecond::new(a, fill~, drop_tol~)` / `@solve.Precond::Ilut` (`"ilut"`) | Nonsymmetric matrices where extra fill reduces iterations; Saad Algorithm 10.6 |
| SSOR | `@solve.SsorPrecond::new(a, omega~)` / `@solve.Precond::Ssor` (`"ssor"`) | SPD matrices; requires `0 < omega < 2`; SPD on SPD inputs |

`@solve.Precond::for_matrix("ssor", a)` picks one by name; all variants
`apply` a preconditioner and reject non-finite results.

## 3. Eigenvalues

| Problem | API |
|---|---|
| Symmetric `A x = lambda x`, few extreme eigenpairs | `@eigen.lanczos(a, k, which=@eigen.WhichEigen::SmallestAlgebraic)` (also `LargestAlgebraic`, `LargestMagnitude`) |
| Symmetric eigenpairs nearest a target `sigma` (smallest magnitude after shift) | `@eigen.lanczos_shift_invert(a, sigma, k)` |
| Generalized symmetric `A x = lambda M x` with SPD `M` | `@eigen.lanczos_generalized(a, m, k, which~)` |
| Generalized eigenpairs near `sigma` with SPD `M` | `@eigen.lanczos_generalized_shift_invert(a, m, sigma, k)` |
| Nonsymmetric real matrix, few eigenvalues (complex conjugate pairs included) | `@eigen.arnoldi_eigen(a, k, which=@eigen.WhichNonsym::SmallestReal)` (also `LargestReal`, `LargestMagnitude`, `krylov_dim~`, `max_restarts~`) |
| Dominant eigenvalue/eigenvector and power iteration | `@eigen.power_iteration(a)` |

Symmetric results (`EigenResult`) contain `values : Array[Double]`,
`vectors : Array[Array[Double]]`, `residuals`, `converged` (count),
`iterations`. Nonsymmetric results (`NonsymEigenResult`) contain
`values : Array[ComplexEigen]` (`re`, `im`), real/imaginary eigenvector arrays
`vectors_re` / `vectors_im`, `residuals`, `converged`, `iterations`. Arnoldi
uses full reorthogonalization and EISPACK `hqr2` real Schur decomposition.

```moonbit
let low = @eigen.lanczos(laplacian, 4, which=@eigen.WhichEigen::SmallestAlgebraic)
println(low.values)
println(low.converged)

let fiedler = @eigen.lanczos_shift_invert(laplacian, 0.0, 3)

let gen = @eigen.lanczos_generalized_shift_invert(stiffness, mass, 0.0, 3)

let adv = @eigen.arnoldi_eigen(adv_mat, 4, which=@eigen.WhichNonsym::SmallestReal)
for lam in adv.values {
  println("\{lam.re} + \{lam.im}i")
}
```

## 4. Reordering, bandwidth, and graphs

| Task | API |
|---|---|
| Reduce bandwidth (RCM) | `@reorder.reorder_rcm(a)` -> `(reordered, perm)` |
| Reduce fill (AMD) | `@reorder.reorder_amd(a)` or `@reorder.approximate_minimum_degree(a)` |
| Apply a permutation to a matrix / vector | `@reorder.permute(a, perm)`, `@reorder.permute_vec(x, perm)` |
| Map a solution back to original ordering | `@reorder.unpermute_vec(x_perm, perm)`, `invert_permutation(perm)` |
| Bandwidth / profile | `@reorder.bandwidth(a)`, `@reorder.profile(a)` |
| Graph analysis | `@graph.adjacency_from_edges`, `laplacian`, `normalized_laplacian`, `connected_components`, `page_rank` |

Permutation convention is `perm[old_index] = new_index` throughout. The direct
factors `LuFactor::new_with_amd`, `LdltFactor::new_with_amd`, and
`lanczos_shift_invert` apply AMD internally and accept/return unpermuted
vectors, so manual permutation is only needed when calling `permute` yourself.

```moonbit
let (ordered, perm) = @reorder.reorder_rcm(a)
let factor = @solve.CholeskyFactor::new(ordered)
let b_perm = @reorder.permute_vec(b, perm)
let x_perm = factor.solve(b_perm)
let x = @reorder.unpermute_vec(x_perm, perm)
```

## 5. Errors and resource limits

All fallible APIs raise `@err.SparseError` (`IndexOutOfBounds`,
`DimensionMismatch`, `NotSquare`, `NotPositiveDefinite`, `SingularPivot`,
`NotConverged`, `UnsupportedMatrix`, `ParseError`).
Shapes are limited to 1,000,000 per dimension, sparse entries to 10,000,000,
and dense arrays to 30,000,000 elements; violations raise `SparseError`
instead of allocating. `new_unchecked` and mutable backing-array access remain
trusted APIs whose invariants are the caller's responsibility. Solver
convergence is checked with compensated per-row-scaled residuals; small
residuals do not imply small solution error on ill-conditioned matrices (use
`solve_refined` or direct factors there).
