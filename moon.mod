// Sparse linear algebra for MoonBit.
//
// Documentation: https://docs.moonbitlang.com/en/latest/toolchain/moon/module.html

name = "lhw153766-ctrl/sparse-linalg"

version = "0.3.0"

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
  "cholesky",
  "lu",
  "amd",
  "ilut",
  "eigenvalues",
  "lanczos",
  "numerical",
]

description = "Numeric sparse matrix storage (COO/CSR/CSC), sparse kernels, AMD reordering, direct (Cholesky/LU) and iterative (CG/BiCGSTAB/GMRES/MINRES/LSQR) solvers, IC(0)/ILUT preconditioners, and symmetric Lanczos eigenvalue solvers for MoonBit."

preferred_target = "wasm"

supported_targets = "all"
