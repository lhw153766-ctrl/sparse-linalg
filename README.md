# sparse-linalg

[![mooncakes.io](https://img.shields.io/badge/mooncakes.io-0.3.0-blue)](https://mooncakes.io/docs/lhw153766-ctrl/sparse-linalg)
[![CI](https://github.com/lhw153766-ctrl/sparse-linalg/actions/workflows/ci.yml/badge.svg)](https://github.com/lhw153766-ctrl/sparse-linalg/actions/workflows/ci.yml)
[![license](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)

Numeric sparse linear algebra for MoonBit: compressed storage, sparse kernels,
fill-reducing orderings, direct and iterative solvers, preconditioners, and
symmetric eigenvalue solvers that work on matrices too large to store densely.

Package
[`lhw153766-ctrl/sparse-linalg@0.3.0`](https://mooncakes.io/docs/lhw153766-ctrl/sparse-linalg).

A 100,000 x 100,000 matrix with about ten non-zeros per row has 10<sup>10</sup>
dense entries — roughly 80 GB as `Double`, which no machine you are likely to
be sitting at will allocate. The same matrix in compressed sparse row form
holds about 10<sup>6</sup> entries, a few megabytes. Every routine here works on
that second representation.

**Status:** active. Storage formats, sparse kernels, direct/iterative solvers,
preconditioners, symmetric/generalized Lanczos, and nonsymmetric Arnoldi
eigensolvers are tested across `wasm`, `wasm-gc`, `js`, and `native`.

## What is here

| Package | Contents |
|---|---|
| `types` | `SparseError`, `Shape`, index validation |
| `coo` | Triplet storage and assembly, summing duplicate coordinates |
| `csr` | Compressed sparse row: `y = A x`, `y = alpha A x + beta y`, diagonal, symmetry check |
| `csc` | Compressed sparse column: `y = A^T x`, `O(nnz)` conversions |
| `ops` | Addition, subtraction, transposition, sparse-dense and sparse-sparse products |
| `solve` | Sparse Cholesky (with `solve_lower`/`solve_upper`), Gilbert-Peierls sparse LU (partial pivoting + AMD, `solve_multi`, `refactorize`), CG, BiCGSTAB, GMRES, MINRES, LSQR, Jacobi, ILU(0), IC(0), ILUT(p, tau), and SSOR preconditioners |
| `eigen` | Symmetric Lanczos with full reorthogonalization, shift-and-invert Lanczos, generalized symmetric Lanczos (`A x = λ M x`, Cholesky and shift-and-invert), nonsymmetric Arnoldi (`hqr2` real Schur decomposition), and power iteration |
| `reorder` | Reverse Cuthill-McKee, Approximate Minimum Degree (AMD), vector permutation helpers, bandwidth and profile measurement |
| `io` | Matrix Market (`.mtx`) reading and writing |
| `graph` | Degree, adjacency construction, Laplacians, connected components, PageRank |
| `semiring` | `BoolSemiring` and `MinPlus`, which turn the same product into reachability or shortest paths |

10,749 lines of non-test MoonBit across 11 library packages and 9 examples, plus
8,469 lines of tests (364 tests passing on `wasm`, `wasm-gc`, `js`, and `native`).

## What's new in 0.3.0

- **SSOR preconditioner** (`solve/ssor.mbt`): `SsorPrecond` (`0 < omega < 2`),
  integrated into `Precond::Ssor` and `Precond::for_matrix("ssor", a)`. SPD on
  SPD matrices, usable with CG, MINRES, BiCGSTAB, and GMRES.
- **LU factor reuse** (`solve/lu.mbt`): `LuFactor::solve_multi` for multiple
  right-hand sides and `LuFactor::refactorize` reusing the cached AMD ordering
  with full Gilbert-Peierls partial pivoting.
- **Cholesky triangular helpers** (`solve/cholesky.mbt`): public
  `solve_lower` and `solve_upper`.
- **Generalized symmetric eigenvalues** (`eigen/generalized.mbt`):
  `lanczos_generalized` (`L^{-1} A L^{-T}` via sparse Cholesky of SPD `M`) and
  `lanczos_generalized_shift_invert` (M-orthogonal Lanczos via AMD-ordered
  sparse LU on `A - σ M`).
- **Nonsymmetric Arnoldi eigensolver** (`eigen/arnoldi.mbt`): full-reorthogonalized
  Arnoldi with explicit restarts, EISPACK `hqr2` real Schur decomposition
  (`H Z = Z T`), and quasi-triangular real/complex eigenvector extraction.
- **Round-6 adversarial audit** (`audit/round6_v02_test.mbt`): exercises
  empty/`1×1`/singular/NaN/dimension-mismatch/omega/preconditioner edge cases
  across all v0.2.0 and v0.3.0 modules.
- **Runnable example** (`examples/arnoldi_and_generalized`):

```text
moon run examples/arnoldi_and_generalized
1. 2D advection-diffusion (8x8 = 64 unknowns, Pe=1.5) via Arnoldi
   converged = 4/4 in 144 matvecs
   lambda_0 = 2.1206147584270663 + 1.7129274485995651i  (res = 5.1889248923812805e-12)
   lambda_1 = 2.1206147584270663 + -1.7129274485995651i  (res = 5.1889248923812805e-12)
   lambda_2 = 2.120614758428182 + 2.1012165780322243i  (res = 1.3514401690556777e-13)
   lambda_3 = 2.120614758428182 + -2.1012165780322243i  (res = 1.3514401690556777e-13)
2. 1D FEM consistent-mass rod K x = lambda M x (24 DOFs)
   converged = 3/3 in 24 iters
   lambda_0 = 0.01581215856877291  (err = 2.7998436902265667e-15, res = 6.306191811766956e-15)
   lambda_1 = 0.0634986533968474  (err = 3.70536934468646e-15, res = 5.63874822773524e-15)
   lambda_2 = 0.14381338873458624  (err = 1.9984014443252818e-15, res = 4.730903327472848e-15)
3. 20x20 Poisson CG iterations (tol=1e-10)
   identity = 40, ssor(1.5) = 20, ic0 = 23
```

## What's new in 0.2.0

- **AMD fill-reducing ordering** (`reorder/amd.mbt`): quotient-graph Approximate
  Minimum Degree ordering with element absorption, `reorder_amd`, `permute_vec`,
  and `unpermute_vec`.
- **Gilbert-Peierls sparse LU** (`solve/lu.mbt`): left-looking sparse LU with
  partial/threshold pivoting, optional symmetric AMD ordering (`new_with_amd`),
  `solve`, `solve_transpose`, `log_abs_determinant`, and `solve_lu`.
- **IC(0) and ILUT(p, tau) preconditioners** (`solve/ilut.mbt`): zero-fill
  incomplete Cholesky (with optional diagonal shift) and Saad Algorithm 10.6
  dual-threshold incomplete LU, integrated into `Precond`.
- **MINRES and LSQR** (`solve/minres_lsqr.mbt`): Paige-Saunders MINRES for
  symmetric indefinite systems and Golub-Kahan LSQR for overdetermined,
  underdetermined, and Tikhonov-damped rectangular sparse least squares.
- **Sparse symmetric eigenvalues** (`eigen/lanczos.mbt`): full-reorthogonalized
  Lanczos with EISPACK-style implicit Wilkinson-shift QR (`tql2`),
  shift-and-invert Lanczos via AMD-ordered sparse LU, and power iteration.
- **Expanded verification & examples**: independent dense Jacobi eigensolver
  and dense normal-equations oracle in `integration/`, 5 new randomized
  differential tests, and 3 new runnable examples:

```text
moon run examples/sparse_lu
2D advection-diffusion (20x20 = 400 unknowns, nnz = 1920)
  LU (natural) : factor nnz = 16038 (L=8019, U=8019), rel_res = 1.0604911911793198e-15
  LU (AMD)     : factor nnz = 7560 (L=3780, U=3780, 47.13804713804714% of natural), rel_res = 5.927993754276438e-16
  GMRES+ILU(0) : iters = 8, converged = true, rel_res = 6.1193402342243775e-12
  GMRES+ILUT   : nnz = 4238, iters = 4, converged = true, rel_res = 6.856336040673007e-11

moon run examples/spectral_partition
Spectral partitioning of a 2-community graph (40 vertices, nnz = 366)
  converged pairs : 3/3 in 17 iterations
  lambda_1        : 1.1449174941446927e-15  (res = 4.06131562822854e-15)
  lambda_2 (Fiedler): 0.2518240734737227  (res = 9.567282900328307e-15)
  lambda_3        : 2.686248485324961  (res = 7.706956083993814e-14)
  community recovery: 40/40

moon run examples/least_squares
Sparse least squares (120x40, nnz = 354)
  undamped : iters = 4, converged = true, ||A^T r|| = 3.5542546247416714e-14, ||x - x_true|| = 0.020649449081973508
  damped   : damp = 0.5, iters = 4, converged = true, ||grad|| = 3.054163442576831e-14, ||x|| = 7.674431075539919
```

## Install

Add the dependency to your `moon.mod`:

```
import {
  "lhw153766-ctrl/sparse-linalg@0.3.0",
}
```

Declare the packages you use in your `moon.pkg`:

```
import {
  "lhw153766-ctrl/sparse-linalg/coo" @coo,
  "lhw153766-ctrl/sparse-linalg/solve" @solve,
}
```

## Usage

### Assemble from coordinates

Real matrices arrive as a list of `(row, col, value)` triples. `Coo` accepts
them in any order and allows repeats, summing duplicates during conversion — so
a finite-element assembly loop can simply append without tracking which
coordinates it has already touched.

```moonbit
let a : @coo.Coo[Double] = @coo.Coo::empty(3, 3)
a.push(0, 0, 2.0)
a.push(1, 1, 3.0)
a.push(2, 2, 4.0)
a.push(0, 1, -1.0)
a.push(1, 0, -1.0)   // the mirror of the previous entry
let csr = a.to_csr()
```

### Multiply

```moonbit
let y = csr.spmv([1.0, 1.0, 1.0])
```

`spmv` touches each stored entry once, so its cost is `O(nnz)` regardless of how
many zeros the dense form would have held.

### Solve

Iterative solvers need one product per iteration and take a preconditioner:

```moonbit
let opts = @solve.SolverOptions::new(1.0e-10, 5000)
let result = @solve.cg(a, b, options=opts, precond=@solve.Precond::Ilu0(@solve.Ilu0Precond::new(a)))
println(result.converged)   // true
println(result.iterations)  // 80
println(result.residual)    // 7.5e-11
```

`converged` is reported separately from `iterations`, so "solved" is
distinguishable from "ran out of budget"; a result that did not converge still
holds the best iterate reached.

Direct factorisation, when the matrix is symmetric positive definite:

```moonbit
let factor = @solve.CholeskyFactor::new_checked(a)
let x = factor.solve(b)
println(factor.log_determinant())
```

`new_checked` verifies symmetry first. `new` skips that check, which is what a
caller holding only one triangle wants and what a caller who is not sure does
not.

### Reorder before factorising

A sparse factor fills in, and how much depends on the elimination order:

```moonbit
let (ordered, perm) = @reorder.reorder_rcm(a)
let factor = @solve.CholeskyFactor::new(ordered)
```

The permutation uses the convention `perm[old_index] = new_index`, so a
right-hand side has to be permuted the same way before it can be used with the
reordered matrix.

### Read a Matrix Market file

```moonbit
let file = @io.parse_matrix_market_full(text)
println(file.header.symmetry)     // symmetric
println(file.matrix.nnz())        // stored triples, after mirroring
let a = file.matrix.to_csr()
```

The package works on strings rather than files, so it keeps working on backends
without a filesystem.

### Graphs

```moonbit
let adjacency = @graph.adjacency_from_edges(n, [(0, 1), (1, 2)])
let laplacian = @graph.laplacian(adjacency)
let ranks = @graph.page_rank(link_matrix)
```

## Examples

Nine runnable programs, each printing what it computed so the output can be
checked by eye:

```
moon run examples/poisson
moon run examples/reordering
moon run examples/reachability
moon run examples/pagerank
moon run examples/matrix_market
moon run examples/sparse_lu
moon run examples/spectral_partition
moon run examples/least_squares
moon run examples/arnoldi_and_generalized
```

`examples/poisson` solves the 2D Poisson equation on a 100x100 grid (9,604
unknowns, 47,628 stored entries, 0.05% dense) and checks the answer against the
closed-form solution. Conjugate gradient with ILU(0) converges in 80 iterations
to a relative residual of 7.5e-11; the error against the exact solution is
8.4e-5, which is the `O(h^2)` discretisation error for this grid spacing rather
than a solver error, and the direct factorisation agrees with it to 3.7e-12.

`examples/reordering` measures what reordering buys, on a 60x60 grid Laplacian
under three numberings of the same matrix:

| numbering | bandwidth | factor entries |
|---|---|---|
| natural (row-major) | 60 | 216,059 |
| scrambled | 3,558 | 1,072,317 |
| scrambled, then RCM | 60 | 149,330 |

The natural ordering is the baseline on purpose: for a grid it is already good,
and it would be easy to claim an improvement that is not there. RCM recovers
the bandwidth of the scrambled matrix exactly and ends up with a factor smaller
than the natural numbering's, without being told the matrix is a grid.

## Performance

`moon bench` measures the kernels. On a tridiagonal system, ten times the
stored entries takes ten times as long — which is the property that matters,
since the dense counterpart of the 10000-point case would hold 100,000,000
entries:

| kernel | time |
|---|---|
| `spmv` CSR, 1000x1000, 2,998 stored entries | 12.95 µs |
| `spmv` CSC, 1000x1000 | 14.53 µs |
| `spmv_transpose` CSC, 1000x1000 | 12.91 µs |
| `spmv_add`, 1000x1000 | 12.46 µs |
| `spmv` CSR, 10000x10000, 29,998 stored entries | 129.32 µs |

Solver & preconditioner benchmarks (`moon bench -p lhw153766-ctrl/sparse-linalg/solve --release`, measured 2026-12-21):

| benchmark | time (mean ± σ) |
|---|---|
| `cg cold start, 1600 unknowns` | 4.66 ms ± 194.22 µs |
| `cg warm start, same system` | 3.28 ms ± 127.44 µs |
| `cg cold, ilu0 preconditioned` | 4.63 ms ± 34.84 µs |
| `sparse cholesky factorise, 900 unknowns` | 2.35 ms ± 22.90 µs |
| `cholesky solve, factor already computed` | 227.40 µs ± 2.72 µs |
| `sparse lu (AMD) factorise, 900 unknowns` | 5.76 ms ± 36.87 µs |
| `lu solve, factor already computed` | 94.53 µs ± 1.23 µs |
| `cg + jacobi, 900 unknowns` | 2.40 ms ± 19.24 µs |
| `cg + ssor (omega=1.2), 900 unknowns` | 2.09 ms ± 30.21 µs |
| `cg + ic0, 900 unknowns` | 2.02 ms ± 13.74 µs |
| `gmres + ilut, 900 unknowns` | 3.57 ms ± 48.80 µs |

Reorder and eigensolver benchmarks (`moon bench -p lhw153766-ctrl/sparse-linalg/reorder --target wasm-gc --release` and `.../eigen --target wasm-gc --release`, measured 2026-12-23):

| benchmark | time (mean ± σ) |
|---|---|
| `RCM 30x30 grid (900 nodes)` | 26.47 µs ± 1.16 µs |
| `AMD 30x30 grid (900 nodes)` | 623.28 µs ± 42.99 µs |
| `RCM 301-node star` | 7.41 µs ± 311.64 ns |
| `AMD 301-node star` | 139.01 µs ± 6.21 µs |
| `lanczos, 2 smallest, 196-node grid` | 3.40 ms ± 166.37 µs |
| `lanczos_shift_invert, near 0, 196-node grid` | 686.04 µs ± 41.09 µs |
| `lanczos_generalized M=I, 196-node grid` | 3.46 ms ± 102.68 µs |
| `arnoldi_eigen, 2 largest, 196-node grid` | 2.86 ms ± 26.76 µs |

Local hotspot optimization (no algorithmic or accuracy change): `reverse_cuthill_mckee` now reuses one scratch neighbour array across the BFS loop instead of allocating a fresh array for every visited vertex. Measured before → after (`wasm-gc --release`): RCM on the 30x30 grid `29.01 µs → 26.47 µs`, RCM on the 301-node star `8.74 µs → 7.41 µs` (AMD numbers changed only within run-to-run noise).

## Warm starting

A solver can start from a previous solution, which is what a time-stepping loop
wants:

```moonbit
let result = @solve.cg(a, b, initial=Some(previous_solution))
```

On a 20x20 grid Laplacian, starting from a solution perturbed by 1e-6 takes 26
iterations against 40 from zero. It does not always pay — on a 1D tridiagonal
system with a constant right-hand side the iteration count is the same either
way, because there the convergence is limited by the smoothness of the
right-hand side rather than by the size of the starting residual.

## Reproduce the test suite

```
moon update
moon check --target all
moon build --target all
moon test  --target all
moon fmt --check
```

364 tests, passing on `wasm`, `wasm-gc`, `js` and `native`. CI runs the same
commands on Linux, macOS and Windows (`moon fmt --check` is advisory because
rolling-latest upstream `moon fmt` introduces newer migration rules such as
`Int` -> `Int32` than the pinned local toolchain).

Three kinds of test are used, and the distinction matters:

- **Hand-checked cases** in each package's `*_test.mbt`, where the expected
  value can be derived on paper. The sparse Cholesky tests, for instance, assert
  the exact factor structure of the 2x2 grid stencil, which is short enough to
  work out by hand.
- **Structural invariants**: `L L^T` reconstructs `A`, a permutation really is
  a permutation, `A` and its transpose have the same stored values.
- **Differential tests** in `integration/`, which run every sparse routine
  against an independent dense implementation written from the textbook
  definitions — flat row-major arrays, Gaussian elimination with partial
  pivoting, a different Cholesky. This is the check that catches the failure
  mode the others cannot: a wrong `row_ptr` entry still produces a plausible
  number, so only a second implementation disagrees visibly. The two share no
  code path.

`moon check --deny-warn` is clean.

The published artifact was checked separately from the working tree: version
0.1.0 was installed into a fresh project from the registry, and a test there
resolved the imports through the download and solved a system with both the
direct and the iterative solver. Presence in the registry is not the same as
being installable.

## Numerical and resource limits

Krylov convergence verifies the residual using per-row binary scaling,
compensated summation and multiplication error correction. This preserves
subnormal residuals in mixed-scale systems. A row spanning more than 970
binary orders, or requiring an unrepresentable product correction, raises
`UnsupportedMatrix` instead of silently losing terms. This is a floating-point
check, not an exact certificate for arbitrary condition numbers. CG and
BiCGSTAB can still report numerical breakdown when their recurrence inner
products underflow or overflow. Small residuals do not guarantee small solution
errors on ill-conditioned matrices.

Jacobi requires finite, nonzero diagonals with representable reciprocals;
unrepresentable reciprocals raise `UnsupportedMatrix`. ILU also rejects
non-finite factors and zero pivots. Preconditioner applications reject non-finite
results rather than passing them into a solver.

Each dimension is limited to 1,000,000, including zero-column and zero-row
shapes. Sparse assembly and products are limited to 10,000,000 entries; dense
arrays to 30,000,000 elements. GMRES checks the combined basis and Hessenberg
workspace before allocating. Cholesky checks symbolic fill and factor workspace
before allocating the numeric factor. Capacity errors raise `DimensionMismatch`.
These are resource policy limits, not a promise that every host has enough
free memory. `new_unchecked` and mutable backing-array access remain trusted
APIs: callers must preserve storage invariants.

Matrix Market values use decimal syntax with optional sign, decimal point and
`e`/`E` exponent. Non-finite values, underscore extensions, extra fields and
extra entries are rejected. CRLF, tabs, blank lines and whole-line `%` comments
are supported. Embedded CR separates tokens and never concatenates digits.
Complex/Hermitian and vector objects are not supported.

PageRank returns the last normalized iterate when its iteration budget expires;
the array API does not report convergence status. `tol` bounds successive L1
changes, not distance to the exact stationary distribution. An empty graph
returns an empty vector.

Floating-point `MinPlus` does not promise exact associativity or an algebraic
error bound under cancellation. Overflow saturates to signed infinity, positive
infinity is the absorbing no-path value, and NaN is outside the mathematical
semiring domain. Shortest-path weights exceeding the floating-point range cannot
be distinguished from the corresponding saturated values.

## One product, several algorithms

The storage and the products are generic over the scalar type, which is not a
cosmetic choice: it is what lets the same `spgemm` compute different things.

```moonbit
// Reachability: over the Boolean semiring, add is OR and multiply is AND.
let closure = @ops.spgemm(adjacency, adjacency)

// Shortest paths: over min-plus, add is min and multiply is plus.
let distances = @ops.spgemm(weights, weights)
```

`examples/reachability` runs both over the same code and prints the results. On
its graph the closure finds that going from `a` to `d` costs 4 via `b` and `c`,
against 9 for the direct edge. The `Int64` path keeps exact integer assembly.

## How this relates to the existing MoonBit sparse code

There is an existing sparse implementation in the ecosystem:
`hsy-bit/moonbit-circuit-solver/src/linalg`, the numerical backend of a SPICE
circuit simulator. It overlaps with this project in the solver core — CSR
storage and the sparse product, conjugate gradient, BiCGSTAB, GMRES, ILU(0),
sparse Cholesky, reverse Cuthill-McKee, and Matrix Market.

The boundary is set out capability by capability in
[COMPARISON.md](COMPARISON.md) (including the 2026-12-19 registry scan of 4,596
unique modules). In short: this project adds column storage and the transposed
product, sparse-sparse and sparse-dense products, scalar genericity with two
semirings, a graph layer, AMD fill-reducing ordering, Gilbert-Peierls sparse LU,
ILUT(p, tau), LSQR for rectangular least squares, and symmetric Lanczos
(including shift-and-invert) eigenvalues. `moonbit-circuit-solver/src/linalg`
still uniquely offers TFQMR, block Jacobi preconditioning, and stationary
SOR iterations for circuit simulation.

## License

Apache-2.0. See [LICENSE](LICENSE).

## Development log

[docs/development-log.md](docs/development-log.md) records the design decisions
and trade-offs, the bugs found while building and during the adversarial audit
rounds and how each one was caught, the verification strategy, and the known
limitations — including the ones that are still sharp edges.

## How this relates to the other MoonBit numerical libraries

Short version: the existing libraries are dense and this one is sparse. The
long version, with the registry-wide search behind it, is in
[COMPARISON.md](COMPARISON.md).
