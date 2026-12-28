# AGENTS.md — sparse-linalg

This is a pure [MoonBit](https://docs.moonbitlang.com) numeric sparse linear
algebra library (`lhw153766-ctrl/sparse-linalg`).

Read this entire file before editing code or running refactors.

## 1. Repository Layout & Strict Acyclic Dependencies

- Module manifest: `moon.mod` (`rr_moon_mod` syntax; do not create `moon.mod.json`).
- Package manifests: `moon.pkg` in each directory (`rr_moon_pkg` syntax).
- Strictly acyclic package layering (do **not** re-introduce a cycle such as
  `solve -> reorder -> graph -> solve`):
  - `types/` (`@err`) — `SparseError`, `Shape`, dimension/capacity guards.
  - `coo/`, `csr/`, `csc/` — sparse storage formats and `O(nnz)` conversions.
  - `ops/` — sparse add/sub, transpose, `spmm`, `spgemm`, `identity`.
  - `semiring/` — `BoolSemiring`, `MinPlus` generic scalar adapters.
  - `io/` — string-based Matrix Market (`.mtx`) parser and writer.
  - `graph/` — degree, adjacency, Laplacians, connected components, PageRank
    (imports `solve` **only** `for "test"`).
  - `reorder/` — RCM, quotient-graph AMD, permutation & bandwidth/profile helpers.
  - `solve/` — sparse Cholesky (`solve_lower`/`solve_upper`), Gilbert-Peierls
    sparse LU (`new_with_amd`, `solve_transpose`, `solve_multi`, `refactorize`),
    Krylov solvers (CG, BiCGSTAB, GMRES, MINRES, LSQR), preconditioners
    (Jacobi, ILU(0), IC(0), ILUT(p, tau), SSOR), and compensated residuals.
  - `eigen/` — symmetric Lanczos (full reorthog), shift-and-invert Lanczos,
    generalized symmetric Lanczos (`A x = lambda M x`), nonsymmetric Arnoldi
    (EISPACK `hqr2` real Schur decomposition), and power iteration.
  - `integration/` — independent dense reference implementation and randomized
    differential tests (`for "test"`).
  - `audit/` — multi-round adversarial edge-case, subnormal/overflow, and
    panic-freedom audit suites (`for "test"`).
  - `examples/*/` — runnable demos (`pkgtype(kind: "executable")`).

## 2. Non-Negotiable Guardrails

1. **Zero external dependencies.** Depend only on `moonbitlang/core`. Never add
   third-party packages to `moon.mod`.
2. **All four targets must stay green.** Every library package and test must
   compile and pass identically on `wasm`, `wasm-gc`, `js`, and `native` with
   zero warnings (`--deny-warn`). Keep I/O string-based with no filesystem/FFI
   dependencies in library packages.
3. **Never weaken tests, audits, or tolerances.** Do not delete existing tests,
   weaken `audit/` edge-case checks, or loosen numerical tolerances to make a
   change pass.
4. **No speculative rewrites of core numerical kernels.** Do not refactor
   `solve/cholesky.mbt`, `solve/lu.mbt`, `solve/ilut.mbt`, `solve/krylov.mbt`,
   `solve/minres_lsqr.mbt`, `solve/options.mbt`, `reorder/amd.mbt`,
   `eigen/lanczos.mbt`, `eigen/generalized.mbt`, or `eigen/arnoldi.mbt` unless
   fixing a verified bug with a minimal failing reproduction test first.
5. **Preserve public API invariants.** `new_unchecked` is trusted; all checked
   constructors and solvers must reject invalid dimensions, non-finite inputs,
   and out-of-range parameters with `SparseError` instead of panicking.
6. **Independent differential verification.** Every new solver, preconditioner,
   or eigensolver must be cross-checked against `integration/dense_ref.mbt` (or
   an independent analytical spectrum) in `integration/differential_test.mbt`.
7. **Document every real bug caught.** Record any real bug discovered during
   testing or auditing (symptom, how it was caught, root cause, fix) in
   `docs/development-log.md`.
8. **Complete public documentation & measured claims.** Every `pub` item must
   have a `///` doc comment. Every timing, iteration count, fill-in ratio, LOC,
   and test count in `README.md` or docs must be directly measured from actual
   command runs.

## 3. Coding Conventions & Known Toolchain Pitfalls

- Organize MoonBit files in block style separated by `///|`.
- Prefer assertion tests (`assert_eq`, `assert_true`) for deterministic numeric
  results; use `#derive(Debug)` + `debug_inspect` for structured snapshots.
- Use `#derive(...)` before the type declaration (1.0.0-rc3 syntax); postfix
  `} derive(...)` is a deprecated-syntax warning under `--deny-warn`.
- In black-box tests, explicitly qualify symbols from this package with the
  package prefix (e.g. `@solve.cg`, `@solve.Precond`), never rely on implicit
  test-package imports.
- Keep deprecated blocks in `deprecated.mbt` if ever needed.
- Explicitly import `"moonbitlang/core/math"` / `"moonbitlang/core/bench"` in
  `moon.pkg` (under `for "test"` or `for "wbtest"` when only used in tests) to
  satisfy `--deny-warn`.
- Trait implementations visible across packages require `pub impl`.
- Single-field struct literals require a trailing comma (`{ v, }`).
- Write UTF-8 **without BOM** (a UTF-8 BOM breaks the `moon.mod` lexer).
- Never commit temporary files such as `uncovered.log`.

## 4. Toolchain & Scope Discipline

- Required toolchain: `moonc >= 1.0.0-rc3` (verify with `moon version --all`).
  The codebase is formatted to the 1.0.0-rc3 rules and must keep
  `moon fmt --check` at zero diff.
- Work in **small, single-package, atomic tasks** (one package, one feature, or
  one audit round per commit). Run `moon info` and check `.mbti` diffs after
  every change: if `.mbti` is unchanged, the public API surface did not shift.
- Do **not** mix toolchain-wide `moon fmt` migration churn with feature or
  bugfix changes; if migrating the codebase to a newer toolchain, do it in a
  dedicated change and verify all four targets.

## 5. Mandatory Verification Gate

Run and verify all of these before finishing any task:

```bash
moon version --all
moon info
moon fmt
moon check --target all --deny-warn
moon build --target all
moon test --target all
moon test --target all --release
moon fmt --check
```

For coverage-driven test sprints:

```bash
moon test --enable-coverage -p lhw153766-ctrl/sparse-linalg/<pkg>
moon coverage analyze > uncovered.log
# Inspect uncovered.log, then delete it before committing.
```

For performance benchmarks (`bench_test.mbt` using `@bench.T`, hoisting matrix
assembly and factorization outside the timed closure when timing solves):

```bash
moon bench -p lhw153766-ctrl/sparse-linalg/<pkg> --release
```
