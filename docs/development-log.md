# Development log

An account of how this library was built: the decisions, the trade-offs, the
bugs that were found and — more usefully — how each one was found, and what is
not done. Written to be read by someone who has to judge whether the code can
be trusted, so the failures are in here alongside the successes.

## Scope

The library is numeric sparse linear algebra. That boundary was chosen because
it is the one thing the MoonBit ecosystem does not already have: the existing
numerical libraries are dense, and the one sparse matrix type that exists
(`CAIMEOX/symbit`) holds symbolic expressions, not floating-point numbers.
`COMPARISON.md` records the registry-wide search behind that claim.

The scope was deliberately kept to algorithms that are *specified* rather than
*invented*: storage formats, the sparse products, four solvers, two
preconditioners, one reordering heuristic, one file format. Every one of them
has a textbook description and a known-correct answer, which is what makes the
verification below possible.

What was left out, and why:

- **No dense linear algebra.** A small dense matrix is better served by
  contiguous storage, and the existing libraries already do that well. Adding a
  dense path would have meant maintaining two code paths for one job.
- **No minimum-degree or nested-dissection ordering.** Both generally beat
  reverse Cuthill-McKee, and both are considerably more code. RCM is the honest
  entry point: cheap, well defined, and it reduces the fill on the cases where
  numbering is arbitrary.
- **No sparse LU with partial pivoting.** Sparse Cholesky covers the symmetric
  positive definite case, and the Krylov methods cover the rest. A sparse LU
  needs dynamic data structures and a pivoting strategy that interacts with the
  fill, which is a project in itself.
- **No complex scalars.** The Matrix Market reader refuses complex input rather
  than silently keeping the real part. Accepting a matrix and quietly discarding
  half of it would be worse than an error.

## Design decisions

**Storage and kernels are generic; the solvers are `Double`.** The formats and
the products are generic over any scalar with `Add`, `Mul` and `Default`, so
`Double`, `Float` and `Int64` all work — the tests include an `Int64` case that
asserts `9000000000000 + 7` is not swallowed by floating point. The solvers are
not generic, because every one of them needs a convergence test of the form "is
this residual small enough", which only means something for floating point.
Making them generic would have meant pretending otherwise.

**A custom scalar trait was tried and abandoned.** The first attempt defined a
`SparseScalar` trait carrying the arithmetic plus conversions to and from
`Double`, so the solvers could be generic too. Two problems killed it: this
toolchain's `impl` blocks promote method names to package-level identifiers, so
implementing the same trait for `Double` and `Float` in one package collides;
and implicit method promotion for built-in types is deprecated, so
`(2.0).to_f64()` does not resolve. The design that survived uses the core traits
for storage and arithmetic, and restricts the solver layer to `Double`.

**Both CSR and CSC, not one of them.** CSC earns its place because `A^T x` is a
plain product in CSC and needs a transpose in CSR, and the non-symmetric solvers
want `A^T x`. The conversion between the two is a counting sort — `O(nnz)`, no
comparison sort — because the destination order is determined by the pointer
array rather than by ordering values.

**Validation at the boundary, not in the inner loop.** `Csr::new` checks every
structural invariant: pointer array length, monotonicity, that it starts at zero
and ends at `nnz`, that column indices are in range and strictly increasing
within a row. `Csr::new_unchecked` skips all of it for builders that have just
produced valid arrays. The cost is paid once at construction, and a malformed
matrix is rejected where it is built rather than producing plausible wrong
numbers a hundred lines later.

**I/O works on strings, not files.** The Matrix Market package takes and returns
`String`. This keeps it working on `wasm` and `wasm-gc`, which have no
filesystem, and it is why the whole test suite runs on all four backends. The
cost is that a caller with a file has to read it themselves.

**Preconditioners are an enum, not a trait.** A trait would let callers add
their own, but this toolchain's trait dispatch and method-promotion rules made
that awkward, and an enum keeps every built-in variant visible in the generated
interface.

**Solvers report `converged` separately from `iterations`.** A result that ran
out of budget still holds the best iterate reached, and a caller needs to be
able to tell "solved" from "gave up" without inferring it from a residual.

## Bugs found, and how

These are the interesting part. Each one is a case where the code was wrong and
the tests that existed at the time did not notice.

**The transpose did not transpose.** `ops::transpose` converted CSR to CSC and
back. That is a re-layout, not a transpose: the shape came back unchanged. The
round-trip test passed, the symmetric-matrix test passed, and the `transpose ∘
transpose = identity` test passed — all three are satisfied by a function that
does nothing. Only the rectangular test caught it, because only a rectangular
matrix has a shape that can be wrong. The fix was to reinterpret the row arrays
as column arrays, which *is* the transpose, and the test suite gained an
entry-by-entry check on a non-symmetric rectangular matrix plus a cross-check
that `transpose(A).spmv(x)` equals `Csc::spmv_transpose(x)`.

**The CSR/CSC conversion crashed on an empty matrix.** The scatter sized its
output arrays from `vals[0]`, which does not exist when there are no stored
entries. Every test used a non-empty matrix, so nothing failed until a transpose
of an empty matrix was tried. The fix is an early return for the empty case.

**The Laplacian counted self-loops.** `L = D - A` is conventionally defined so
that a self-loop cancels out, leaving the row sums at zero. The implementation
added the self-loop to the diagonal instead, so a graph with a self-loop had row
sums equal to the loop weight. The hand-written tests all used loop-free graphs.
The differential test — which builds `D - A` densely from the same adjacency
matrix — failed on a random graph that happened to contain one.

**The permutation convention was inconsistent.** `permute` implemented
`B[perm[i]][perm[j]] = A[i][j]` while `reverse_cuthill_mckee` returned the
inverse of that, so RCM was applied as its own inverse. The result was a valid
permutation, a symmetric matrix, an unchanged number of stored entries, and a
*bandwidth that went up instead of down*. The bug was invisible to every
structural check; it took measuring the bandwidth and finding it worse than the
input. Both functions now use `perm[old] = new`, documented at both sites, and
the tests assert that the bandwidth actually falls.

**The reordering tests reused an unpermuted right-hand side.** Solving the
reordered system with the original `b` is wrong: row `perm[i]` of the reordered
matrix corresponds to row `i` of the original and must carry `b[i]`. The test
passed anyway, because the vector it used happened to be constant. It was only
caught when the same scenario was written with a random right-hand side in the
differential suite. The reordering test now uses a non-constant `b` so it cannot
pass by accident.

**The Matrix Market comment filter also removed the banner.** The banner line
begins with `%%`, like a comment, so filtering comment lines dropped it and the
parser then read the size line as a header. Every coordinate-format test failed
with "header needs five fields". The banner is now taken off the front before
comments are dropped.

**The closure algorithm in my own test was wrong.** The first version of the
semiring tests accumulated the powers `A, A^2, A^4, A^8` and called that a
transitive closure. It is not: it covers only path lengths that are powers of
two, so the three-step cycle `a -> b -> c -> a` is missed and vertex `a` appears
not to reach itself. Squaring the *accumulated* relation is what works. The
library was right and the test was wrong, and the corrected test now says so in
a comment.

**Two test expectations were wrong, not the code.** Worth recording because it
cuts the other way: on the fill-in test the expected count of 13 was wrong
because the comparison was against the wrong baseline — `A` stores both
triangles and `L` only one, so the right baseline is 8, and the measured 9 is
exactly one fill entry. And on the preconditioned CG test, the assertion that
plain CG would converge was wrong: it stalls at 2.2e-10, which is the double
precision floor for that condition number. Both tests were rewritten to assert
what is actually true, and the second one became a better test — it now asserts
that Jacobi reaches a residual plain CG cannot.

## Toolchain findings worth writing down

Three things about this toolchain cost real time and are not documented in the
places I looked. They are recorded here because the next person will hit them.

- **A trait implementation needs an explicit `pub` to be visible outside its own
  package.** Without it the implementation works inside the defining package and
  fails to resolve everywhere else, and the error says only that the type does
  not implement the trait. I lost an hour to this before finding `pub impl` in a
  generated interface.
- **A tuple struct does not pick up a core trait implementation.** `struct W(Double)`
  with `impl Add for W` does not resolve, while `struct W { v : Double }` does.
- **A struct literal needs a trailing comma or it parses as a block.**
  `{ v }` is ambiguous; `{ v, }` is a struct.

Two of these were found by building the semiring package, which exists partly to
make the genericity claim testable. That was worth doing for its own sake: the
claim would have been false as first written, and only running it showed that.

## Verification strategy

Hand-checked expectations are necessary and not sufficient. They verify the
cases the author thought of. For sparse index arithmetic specifically, there is
a worse problem: **the failure mode is silent**. A wrong `row_ptr` entry still
produces a number, it is still lower triangular, it still looks like a solution.
Nothing about the output announces that it is wrong.

So `integration/` contains a second implementation, written from the textbook
definitions and sharing no code path with the first: one flat row-major array
with no index arrays at all, Gaussian elimination with partial pivoting, and an
independently written Cholesky. Thirteen randomised differential tests run every
sparse routine against it. Random inputs come from a deterministic generator, so
a failure is reproducible.

That arrangement found the Laplacian self-loop bug, and it would have found the
transpose bug immediately.

The plan had been to use an existing library as the external oracle, which is a
stronger claim than a second implementation by the same author. That was
dropped: the candidate, `amor2025/moonNum`, pulls in `Kaida-Amethyst/openblas`
and then `Kaida-Amethyst/python`, whose prebuild script runs `python3` and broke
`moon test` locally. Shipping a dependency that breaks the test command to get a
nicer verification story is a bad trade, and `COMPARISON.md` records the
decision.

## Use of AI

The code, tests and documentation were written with AI assistance. Saying so is
required, and it is also the honest description: the algorithms were specified
by the author, taken from the references in the proposal, and the AI wrote much
of the implementation from those specifications.

What that means for anyone reviewing this:

- Every algorithm is standard and named. Nothing here was invented by the AI,
  and nothing was ported from another codebase. There is no third-party code to
  trace, and no dependency beyond `moonbitlang/core`.
- The bugs listed above are the evidence that the output was not taken on
  trust. Six of them were found by tests rather than by reading, and two of
  those were only found because a test measured a *property* (bandwidth falls,
  the row sums vanish) rather than an expected value.
- The claims in the README are measurements, not estimates. The benchmark
  numbers, the iteration counts, the fill-in ratios and the memory figures all
  come from running the code, and the commands to reproduce them are in the
  README.

## Known limitations

- Reverse Cuthill-McKee is a heuristic and is not optimal. On the natural
  row-major numbering of a grid it is barely better, which is why
  `examples/reordering` reports the natural ordering as a baseline instead of
  only showing the favourable comparison.
- The iterative solvers have no restart strategy beyond GMRES's fixed restart,
  and no deflation. On a matrix with a few outlier eigenvalues they will be
  slow, and the caller has to notice and switch preconditioner.
- `CholeskyFactor::new` reads only the upper triangle of `A` and does not
  verify symmetry: a caller who passes an asymmetric matrix gets the factor of
  its symmetric part, silently. That is deliberate — a caller holding one
  triangle should not be forced to store both — and `new_checked` verifies
  symmetry first for a caller who is not sure. The sharp edge is that `new` is
  the shorter name.
- The reordering and PageRank routines pick their starting vertex by a linear
  scan for the minimum degree, which is `O(n)` per connected component. That is
  fine for the sizes in the examples and would need a bucket queue to scale.
- No 64-bit index type. `Int` is 32-bit, so a matrix with more than about two
  billion stored entries cannot be addressed. That is far beyond the intended
  range but it is a real ceiling.

## v0.2.0 (2026-12-19)

A major numerical expansion adding five cohesive modules on top of v0.1.3
(3,603 new standalone lines across `reorder/amd.mbt`, `solve/lu.mbt`,
`solve/ilut.mbt`, `solve/minres_lsqr.mbt`, `eigen/lanczos.mbt`, their unit
tests, and three new runnable examples, plus +288 lines in `integration/`).

### Architectural change: acyclic package layering

Adding `LuFactor::new_with_amd` required `solve` to import `reorder`, which
revealed an existing cycle (`solve -> reorder -> graph -> solve`). Inspecting
the usages showed `graph/graph.mbt` only called `@solve.sub_vec` once (in
`jacobi_sweeps`), while `graph/graph_test.mbt` called `@solve.relative_residual`,
`@solve.solve_cholesky`, and `@solve.cg`. Replacing that single subtraction in
`graph/graph.mbt` and moving `solve` to `for "test"` in `graph/moon.pkg`
restored a strictly acyclic layering:
`types -> coo/csr/csc -> graph -> reorder -> solve -> eigen -> integration`.

### Algorithms added and choices made

- **AMD ordering (`reorder/amd.mbt`)**: quotient-graph Approximate Minimum
  Degree on the symmetrized pattern `A + A^T` with element absorption and
  intrusive doubly linked degree buckets. On a 30-node arrow matrix it reduces
  symbolic Cholesky factor size from 465 entries (full lower triangle) to 59
  entries (zero fill-in). Note that when 28 of 29 spokes are eliminated, hub 0
  and the remaining spoke form a `K2` clique with equal degree 1, so the hub
  naturally lands at position 28 (or 29) — both give zero fill-in.
- **Gilbert-Peierls sparse LU (`solve/lu.mbt`)**: iterative postorder DFS reach
  (avoiding recursion limits on deep graphs), sparse triangular solve over the
  reach set, threshold partial pivoting (`pivot_tol` in `(0, 1]`), optional
  symmetric AMD ordering (`new_with_amd`), `solve_transpose`, and signed
  `log_abs_determinant`. On the 20x20 advection-diffusion example (400 unknowns,
  1,920 non-zeros), AMD reduced factor size from 16,038 to 7,560 entries
  (47.1% of natural ordering) with relative residual `5.93e-16`.
- **IC(0) and ILUT(p, tau) (`solve/ilut.mbt`)**: IC(0) uses two-pointer sparse
  merges over sorted lower-triangular CSR rows (optional diagonal shift).
  ILUT(p, tau) implements Saad Algorithm 10.6 using a binary min-heap to keep
  eliminated columns `k < i` in exact ascending order even under fill-in. On
  the advection-diffusion example, `GMRES+ILUT` converged in 4 iterations
  against 8 for `GMRES+ILU(0)`.
- **MINRES and LSQR (`solve/minres_lsqr.mbt`)**: Paige-Saunders MINRES rejects
  non-symmetric matrices and non-SPD preconditioners (`Ilu0`/`Ilut` or negative
  `r^T M^-1 r`). Paige-Saunders LSQR handles overdetermined, square, and
  underdetermined matrices with optional Tikhonov damping `damp`, verifying
  either consistent residual (`damp == 0`) or normal-equation relative residual
  `||A^T r - damp^2 x|| / (||A||_F ||r|| + damp^2 ||x||)` with true sparse
  products.
- **Symmetric Lanczos eigenvalues (`eigen/lanczos.mbt`)**: EISPACK-style
  implicit Wilkinson-shift QR (`tql2`) paired with two-pass Classical
  Gram-Schmidt full reorthogonalization and invariant-subspace breakdown
  restarts. `lanczos_shift_invert` reuses `LuFactor::new_with_amd` on
  `A - sigma I`. Verified against analytical 1D/2D Dirichlet Laplacian spectra,
  Fiedler vector community recovery (40/40 on `examples/spectral_partition`),
  and an independent dense cyclic Jacobi eigensolver in `integration/`.

### Updated verification and remaining limitations

- Five new randomized differential tests in `integration/differential_test.mbt`
  compare `LuFactor` (plain & AMD, `solve` & `solve_transpose`), `minres`,
  `lsqr` (undamped & damped), `Ic0`+CG / `Ilut`+GMRES, and `lanczos` /
  `lanczos_shift_invert` against independent dense implementations
  (`dense_solve`, `dense_least_squares`, `dense_sym_eigen`). Total: 347/347
  passing across `wasm`, `wasm-gc`, `js`, and `native`.
- Remaining limitations: nested-dissection ordering, complex scalars, and
  64-bit indices remain out of scope.

## v0.3.0 (2026-12-21)

Expanded `sparse-linalg` from 15,585 to **17,742** MoonBit lines (10,515
non-test + 7,227 test; 357/357 passing across `wasm`, `wasm-gc`, `js`, and
`native`):

- **`solve/ssor.mbt`**: `SsorPrecond` (`0 < omega < 2`, SPD on SPD matrices),
  integrated into `Precond::Ssor` and `Precond::for_matrix("ssor", a)`. On a
  20x20 Poisson grid (`tol = 1e-10`), `cg + ssor(1.5)` converges in **20**
  iterations vs **23** for `ic0` and **40** unpreconditioned.
- **`solve/lu.mbt` & `solve/cholesky.mbt`**: added `LuFactor::solve_multi`,
  `LuFactor::refactorize` (reusing cached AMD ordering with full partial
  pivoting), and public `CholeskyFactor::solve_lower` / `solve_upper`.
- **`eigen/generalized.mbt`**: `lanczos_generalized` (via sparse Cholesky of
  SPD `M`) and `lanczos_generalized_shift_invert` (M-orthogonal Lanczos via
  AMD-ordered sparse LU on `A - σ M`). On the 24-DOF FEM consistent-mass rod,
  all 3 lowest modes match the exact analytical eigenvalues to `<= 3.71e-15`.
- **`eigen/arnoldi.mbt`**: full-reorthogonalized Arnoldi with explicit restarts,
  EISPACK `hqr2` real Schur decomposition (`H Z = Z T`), and quasi-triangular
  complex eigenvector back-substitution. On the 8x8 2D advection-diffusion
  matrix (`Pe = 1.5`), all 4 leftmost complex-conjugate eigenvalues converge in
  144 matvecs with residuals `1.35e-13` to `5.19e-12`.
- **`audit/round6_v02_test.mbt`**: round-6 adversarial audit covering empty,
  1x1, singular, non-finite, dimension-mismatch, and invalid-parameter inputs
  across all v0.2.0 and v0.3.0 routines.
- **`solve/bench_test.mbt`**: added `moon bench --release` benchmarks for AMD
  sparse LU, Jacobi/SSOR/IC(0)-CG, and ILUT-GMRES (recorded in `README.md`).

### Real bug caught during v0.3.0 verification

- **Stale subdiagonal entries in `hessenberg_schur` (`eigen/arnoldi.mbt`).**
  Testing `||H Z - Z T||` on a 5x5 cyclic permutation matrix (5th roots of
  unity) revealed `max_err = 2.18e-10` with `T[4, 1] = 5.91e-11` and
  `T[4, 2] = 4.88e-10`, even though `Z^T Z = I` and all 5 eigenvalues matched
  to `1e-16`. In the Householder bulge-chasing step (`k > m`), the row update
  started at `j = k`, leaving `h[k+1, k-1]` and `h[k+2, k-1]` at their
  pre-reflection values instead of zeroing them; when row 4 deflated early on
  the next iteration, those stale entries remained in `T`. Explicitly zeroing
  `h[k+1, k-1]` (and `h[k+2, k-1]` when `k < n - 1`) for `k != m` restored
  `||H Z - Z T|| < 1e-12`.

## Adversarial audit rounds 6–7 (2026-12-23)

Extended `audit/` with `round6_panic_test.mbt` (4 tests) and
`round7_v03_scale_test.mbt` (3 tests):

- **Round 6 panic safety**: malformed parameters, zero-skip/cancellation
  branches, empty/singular/non-finite matrices, and capacity guards on
  oversized `Csr::new_unchecked(1_000_001, ...)` dimensions across AMD, sparse
  LU (`refactorize`/`solve_multi`/`solve_transpose`), IC(0), ILUT, SSOR,
  MINRES, LSQR, Lanczos, generalized Lanczos, power iteration, and Arnoldi,
  including 6000x6000 valid-pattern workspace-capacity rejections.
- **Round 7 scaling and extreme spectra**: subnormal `5e-324` and extreme
  `1e-250` / `1e+250` scale invariance for every v0.2.0/v0.3.0 routine above,
  plus `arnoldi_eigen` on a pure skew-symmetric matrix, repeated eigenvalues,
  a defective `J_4(3)` Jordan block, the zero matrix, and the 5x5 cyclic
  permutation matrix (5th roots of unity).

Test suite grows from 357 to **364** tests, all passing on `wasm`, `wasm-gc`,
`js`, and `native`.
`moon coverage report -f full_summary` after `moon test --enable-coverage`
shows every v0.2.0/v0.3.0 new file above 90%:

| File | Covered |
|---|---|
| `solve/lu.mbt` | 231/236 (97.9%) |
| `solve/ilut.mbt` | 203/212 (95.8%) |
| `solve/ssor.mbt` | 51/51 (100%) |
| `solve/minres_lsqr.mbt` | 221/239 (92.5%) |
| `eigen/lanczos.mbt` | 333/357 (93.3%) |
| `eigen/generalized.mbt` | 272/281 (96.8%) |
| `eigen/arnoldi.mbt` | 265/288 (92.0%) |
| `reorder/amd.mbt` | 135/136 (99.3%) |

### Real bugs caught during rounds 6–7

1. **Missing dimension-limit validation in v0.2.0/v0.3.0 solvers and
   preconditioners.** A dimension over `MAX_SPARSE_DIMENSION` (constructed via
   the trusted `Csr::new_unchecked`, e.g. `1_000_001 x 1_000_001` with a short
   `row_ptr`) made `Ic0Precond::new` / `SsorPrecond::new` panic by indexing
   past `row_ptr` in `is_symmetric`/`diagonal`, and let `minres`, `lsqr`,
   `lanczos`, `lanczos_shift_invert`, `power_iteration`, generalized Lanczos,
   and `arnoldi_eigen` reach allocation or pattern scans instead of raising
   `SparseError`. *Fix:* call `@err.check_sparse_shape` after the square check
   in `Ic0Precond::new`, `SsorPrecond::new`, `check_system` (covers
   CG/BiCGSTAB/GMRES/MINRES), `lsqr`, `lanczos`, `lanczos_shift_invert`,
   `power_iteration`, `check_gen_args`, and `arnoldi_eigen`. Round-6 tests now
   assert clean `SparseError` rejection for all of them.
2. **LSQR falsely certified subnormal/extreme systems as converged with
   `x = 0`.** For `A = I*5e-324`, `b = 5e-324`, the normal-equation metric in
   `eval_metrics` underflowed `A^T r` and the denominator to zero, so
   `lsqr` returned `x = 0`, `residual = 0`, `converged = true` instead of
   `x = 1`. The same happened on `1e-250` scaled systems. *Fix:* scale `A`,
   `b`, and `damp` by a common factor when `max |A|,|b|` lies outside
   `[1e-100, 1e100]` (repeated `SUBNORMAL_SCALE_FACTOR` up-scaling for tiny
   systems, `1/mag` down-scaling for huge ones), guarding against underflow of
   nonzero matrix entries when scales are mismatched (e.g. `A = 1e-300`,
   `b = 1e308` still raises instead of becoming a zero matrix). The subnormal
   and `1e-250`/`1e250` audit tests now recover `x = 1` and rectangular
   `x = 3`.
3. **MINRES overflowed on large-magnitude systems (`1e+250`).** Its only
   scaling path handled `mag < 1e-100`; for `1e250` scaled matrices
   `beta1_sq = r^T M^-1 r = 1e500` overflowed and raised
   `UnsupportedMatrix`. *Fix:* add a guarded down-scaling path for
   `mag > 1e100` with identity preconditioning (skipping scaling if a nonzero
   matrix entry would underflow to zero, so extreme mismatched scales still
   fail safely). The `1e-250`/`1e+250` tridiagonal tests now converge to
   `x = [1, 1, 1, 1]`.
4. **ILUT drop-tolerance units broke scale invariance.** The threshold
   `tau = drop_tol * ||row_i||` has matrix units, but the elimination loop
   compared it to the dimensionless multiplier `lik = w_k / u_kk`, and
   `select_kept_cols` re-applied the same `tau` to stored `L` multipliers.
   On a `1e250`-scaled tridiagonal SPD matrix all multipliers were dropped,
   and `apply` returned `[0.5625, 0.125, 0.25, 0.5]` instead of `[1,1,1,1]`.
   *Fix:* test the unnormalized `|w_k| < tau` before division and pass a zero
   threshold to `select_kept_cols` for the already-filtered `L` entries (fill
   truncation still applies). Both `1e-250` and `1e+250` preconditioners now
   satisfy the `< 1e-8` solution-accuracy audit assertion.
5. **Arnoldi breakdown test was not scale-free.** The criterion
   `h_next <= 1e-13 * (1 + ||H||)` treated any matrix with magnitude below
   `1e-13` as an invariant-subspace breakdown, zeroed the Hessenberg
   subdiagonal, and returned wrong eigenvalues for tiny-scale matrices (a
   `1e-250`-scaled 2x2 matrix gave `4.64e-250`/`0.36e-250` instead of
   `5.372e-250`/`-0.372e-250`). *Fix:* compare against `1e-13 * ||H||`
   (threshold zero when `H == 0`), and add automatic scaling wrappers for
   extreme magnitudes in `arnoldi_eigen`, `lanczos`, `lanczos_shift_invert`,
   and `lanczos_generalized`.
6. **Lanczos / generalized Lanczos invariant-subspace threshold was not
   scale-free.** `scale = max(|alpha|, 1.0)` made tiny matrices treat a
   perfectly healthy `beta` (`~1e-99` after scaling a `1e-250` matrix) as a
   breakdown and restart with fresh vectors. *Fix:* use
   `scale = max_alpha_seen` when positive, falling back to `1.0` only for an
   exactly zero operator. Subnormal (`5e-324`) and `1e-250`/`1e250` Lanczos,
   shift-invert Lanczos, and generalized Lanczos tests now recover the
   analytical eigenvalues (subnormal shift-invert previously raised
   `UnsupportedMatrix` when `LuFactor::solve` divided by a subnormal pivot).
7. **Generalized shift-and-invert Lanczos overflowed/underflowed the
   M-orthogonal operator for extreme `A`/`M` ratios.** For
   `A = 1e-250*B, M = I`, `lu.solve(M q) ~ 1e250`, so `beta^2 = w^T M w`
   overflowed to `Inf` and raised `UnsupportedMatrix`; for
   `A = 1e250*B, M = I`, a common rescaling shrank `M` and made `beta^2`
   underflow to `0`, returning `8.33e+249` instead of `3.82e+249`. *Fix:*
   normalize only the factorized shifted matrix by
   `d = max|M| / max(|A|, |sigma|*max|M|)` so the operator
   `(d(A - sigma M))^{-1} M` has `O(1)` inverse eigenvalues, and compensate
   the eigenvector-to-eigenvalue mapping with
   `lambda = sigma + (1/d) / mu`. The scaled tests now return
   `3.819660112501051e-251` and `3.81966011250105e+249`.

### Observations (not bugs)

- Defective Jordan blocks are intrinsically ill-conditioned: for `J_4(3)`,
  roundoff `eps` perturbs the 4-fold eigenvalue by `~eps^(1/4) ~ 1e-4`, so
  `arnoldi_eigen` returns `3 +- ~1.07e-4 i` with true residuals `~3e-15` and
  `converged = 4`. The audit asserts `5e-4` eigenvalue accuracy and `1e-8`
  residual accuracy, plus finite residuals for the Jordan case.
- Subnormal eigenvalues are quantized to multiples of `5e-324`; the audit
  asserts sub-ulp closeness to the exact analytical root rather than relative
  percentage accuracy.

## v0.4.0 (2026-12-23)

Expanded `sparse-linalg` to **21,798** MoonBit lines (11,948 non-test across
11 library packages, `integration/` support, and 10 examples; 9,850 test lines);
**381 tests** pass on `wasm`, `wasm-gc`, `js`, and `native`.

- **`solve/lu.mbt` — `LuFactor::solve_refined`**: iterative refinement using
  the existing Gilbert-Peierls factor. Each step forms `r = b - A x` with the
  compensated residual routine, solves `A dx = r`, and accepts `x + dx` only
  when the true compensated relative residual strictly decreases. Attempts at
  least one step whenever `max_steps > 0` (even if the initial residual is
  already below `tol`) and stops after an accepted update reaching `tol` or when
  an update fails to improve. On the 8x8 signed-Pascal system it reduces the
  solution error from `1.71e-10` to `0` with residual `0`.
- **`solve/ldlt.mbt` — `LdltFactor`**: sparse symmetric indefinite LDL^T with
  dynamic diagonal pivoting on top of optional AMD ordering (`new`,
  `new_checked` symmetry validation, `new_with_amd`). Provides `solve`,
  `solve_multi`, `nnz`, Sylvester `inertia() -> (pos, neg, zero)`, `n`, and
  `log_abs_determinant() -> (log|det|, sign)`. Reads the upper triangle (with
  lower-triangle fallback for half-stored input) and rejects non-square,
  non-finite, or singular/zero-pivot matrices. On the 12x12 saddle-point
  example: inertia `(8, 4, 0)`, factor `nnz = 43`, residual `1.25e-13`, max
  solution error `9.09e-13`.
- **`solve/tfqmr.mbt` — `tfqmr`**: transpose-free quasi-minimal residual
  (Freund 1993 / Saad Algorithm 7.8), supporting every `Precond` variant,
  warm starts, extreme-scale normalization, and convergence verification with
  the compensated true relative residual. On the 10x10 convection-diffusion
  example (`n = 100`, `Pe = 1.5`, `tol = 1e-10`): identity BiCGSTAB 28 / GMRES
  49 / TFQMR 52 iterations; ILU(0) 8 / 13 / 14; ILUT 2 / 3 / 3.
- **`examples/saddle_and_refinement`**: tenth runnable example demonstrating
  LDL^T + inertia + MINRES, iterative refinement on the signed-Pascal system,
  and BiCGSTAB/GMRES/TFQMR under identity/ILU(0)/ILUT.
- **`solve/tfqmr.mbt` error-helper refactor**: the repeated raises inside
  `tfqmr` were consolidated into a private `tfqmr_fail(message)` helper; all
  diagnostic strings and behavior are unchanged.

### Real bugs caught during v0.4.0 verification

1. **`solve_refined` skipped refinement when the residual was already below
   `tol`.** The first version returned immediately when
   `relative_residual(a, self.solve(b), b) <= tol`. On the signed-Pascal
   system the initial residual is `9.1e-17` (far below the default `1e-14`),
   yet the solution error was `1.71e-10` because the system is severely
   ill-conditioned and the back-substitution error is not visible in `r`.
   *Caught by:* running `examples/saddle_and_refinement`. *Fix:* only
   short-circuit when `best_res == 0.0`; otherwise always attempt at least one
   refinement step (when `max_steps > 0`) and stop early only after an accepted
   update reaches `tol` or an update fails to strictly improve the compensated
   residual. The example now reaches `max error = 0`, `residual = 0`.
2. **`tfqmr` under/overflowed the recurrence for extreme-magnitude
   right-hand sides.** With tiny/subnormal or very large `b` (e.g. `5e-324` or
   `b` scaled near `1e200`) the BiCG-style inner products `rho = r^T r_tilde`
   underflowed to zero or overflowed even when the matrix itself was moderate,
   producing a spurious breakdown or a non-finite recurrence coefficient.
   *Fix:* when `max|b|` has binary exponent `< -200` or `> 200`, solve the
   exactly power-of-two scaled system `b * 2^{-eb}` (scaling any initial guess
   the same way) via `@math.scalbn`, rescale the solution by `2^{eb}`, and
   verify finiteness and the true compensated relative residual before
   reporting convergence. Combined with the existing system-magnitude
   up/down-scaling and guarded refusal to scale down when a nonzero entry would
   underflow, the round-8 extreme-scale tests now return correct finite
   solutions or a clean `SparseError`.

### Adversarial audit round 8 (2026-12-23)

Added `audit/round8_v04_test.mbt` (4 tests) covering the v0.4.0 surface:

- `solve_refined`: `0x0` systems, invalid `max_steps`/`tol`, dimension
  mismatches, NaN inputs, overflowing candidate updates, non-improving updates
  rejected in favor of the best iterate, and improvement on an ill-conditioned
  Pascal system.
- `LdltFactor`: `0x0` and `1x1`, half-stored input, symmetry checks,
  zero-pivot/singular matrices, non-square/non-finite/oversized dimensions,
  `1e-250`/`1e250` scaling, multiplier/Schur overflow, `solve` input and
  overflow validation, `solve_multi`, `inertia`, and
  `log_abs_determinant`.
- `tfqmr`: dimension/option/initial-guess validation, `0x0` and zero-RHS
  systems, all six `Precond` variants, budget exhaustion, zero matrix,
  `5e-324`, `1e200` diagonal, tiny RHS, and 13 deterministic
  extreme-scale/breakdown inputs (found by a temporary fuzz probe that was
  removed) all returning either a finite solution or a clear `SparseError`.

No silent wrong-answer bug remained after the two fixes above; the audit
uncovered only defensive branches, which were exercised to improve coverage.

Coverage after `moon test --target wasm --enable-coverage`:

| File | Covered |
|---|---|
| `solve/lu.mbt` (including `solve_refined`) | 258/266 (97.0%) |
| `solve/ldlt.mbt` | 175/185 (94.6%) |
| `solve/tfqmr.mbt` | 165/179 (92.2%) |

The 11 library packages plus `integration/` support total **4,358 / 4,707**
coverable lines (92.6%); the raw full-summary total including the executable
example sources is 4,358 / 5,310.

## v0.5.0 — moonc v1.0.0-rc3 migration (2026-12-28)

Verified toolchain: `moon 0.1.20261218` + `moonc v1.0.0-rc3+59b6157b9`
(`moon version --all`). The library was migrated to the 1.0.0-rc3 strict
warning standard without deleting tests, loosening tolerances, or changing
package dependencies, and `moon.mod` was bumped to `0.5.0` for `moonc v1.0.0-rc3`
publication on `mooncakes.io`.

- **Warning [0027] (`deprecated_syntax`)**: moved all postfix `} derive(...)`
  attributes (23 reported warnings across the tree; all 24 derived type
  declarations were normalized) to `#derive(...)` before the type declaration.
- **Warning [0025] (`test_unqualified_package`)**: qualified 12 implicit
  black-box test symbol uses in `solve/v03_test.mbt` with `@solve.` (for
  example `@solve.cg`, `@solve.Precond`, `@solve.SsorPrecond`,
  `@solve.LuFactor`, `@solve.relative_residual`).
- **Warning [0029] (`unused_package`)**: removed the unused
  `moonbitlang/core/double` import from `eigen/moon.pkg`.
- Ran `moon fmt` and `moon info`; `moon fmt --check` exits 0 with zero diff and
  all generated interfaces remain in sync.
- `moon check --target wasm|wasm-gc|js --deny-warn` reports 0 warnings and
  0 errors on each target; the full 381-test suite passes on all backends,
  including the `--release` runs.
- CI now requires `moon check --target all --deny-warn`, `moon test --target
  all --release`, and `moon fmt --check` (the old advisory `continue-on-error`
  formatting step was removed). README and API docs were updated to the
  `moonc >= 1.0.0-rc3` standard and current measured line counts:
  11,948 non-test / 9,850 test lines (21,798 total).
