// Sparse linear algebra for MoonBit.
//
// Documentation: https://docs.moonbitlang.com/en/latest/toolchain/moon/module.html

name = "lhw153766-ctrl/sparse-linalg"

version = "0.4.0"

readme = "README.md"

repository = "https://github.com/lhw153766-ctrl/sparse-linalg"

license = "Apache-2.0"

keywords = [
  "sparse",
  "matrix",
  "linear-algebra",
  "csr",
  "csc",
  "solver",
  "conjugate-gradient",
  "gmres",
  "minres",
  "lsqr",
  "tfqmr",
  "cholesky",
  "lu",
  "ldlt",
  "amd",
  "ilut",
  "ssor",
  "eigenvalues",
  "lanczos",
  "arnoldi",
  "generalized-eigenvalues",
  "numerical",
]

description = "Numeric sparse matrix storage (COO/CSR/CSC), sparse kernels, AMD reordering, direct (Cholesky, LU with iterative refinement, LDL^T with inertia) and iterative (CG/BiCGSTAB/GMRES/MINRES/LSQR/TFQMR) solvers, Jacobi/ILU(0)/IC(0)/ILUT/SSOR preconditioners, and symmetric, generalized, and Arnoldi eigenvalue solvers for MoonBit."

preferred_target = "wasm"

supported_targets = "all"
