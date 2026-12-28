// Tests for symmetric Lanczos, shift-and-invert Lanczos, and power iteration.

///|
fn path_dirichlet_laplacian(n : Int32) -> @csr.Csr[Double] {
  let rp : Array[Int32] = Array::make(n + 1, 0)
  let ci : Array[Int32] = []
  let va : Array[Double] = []
  for i = 0; i < n; i = i + 1 {
    if i > 0 {
      ci.push(i - 1)
      va.push(-1.0)
    }
    ci.push(i)
    va.push(2.0)
    if i + 1 < n {
      ci.push(i + 1)
      va.push(-1.0)
    }
    rp[i + 1] = ci.length()
  }
  @csr.Csr::new_unchecked(n, n, rp, ci, va)
}

///|
fn grid_dirichlet_laplacian(k : Int32) -> @csr.Csr[Double] {
  let n = k * k
  let rp : Array[Int32] = Array::make(n + 1, 0)
  let ci : Array[Int32] = []
  let va : Array[Double] = []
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
fn two_community_laplacian() -> @csr.Csr[Double] {
  // 20 vertices: 0..9 dense cluster A, 10..19 dense cluster B, 2 bridges.
  let n = 20
  let adj : Array[Array[Double]] = Array::makei(n, _ => Array::make(n, 0.0))
  for i = 0; i < 10; i = i + 1 {
    for j = i + 1; j < 10; j = j + 1 {
      adj[i][j] = 1.0
      adj[j][i] = 1.0
    }
  }
  for i = 10; i < 20; i = i + 1 {
    for j = i + 1; j < 20; j = j + 1 {
      adj[i][j] = 1.0
      adj[j][i] = 1.0
    }
  }
  adj[0][10] = 1.0
  adj[10][0] = 1.0
  adj[1][11] = 1.0
  adj[11][1] = 1.0
  let rp : Array[Int32] = Array::make(n + 1, 0)
  let ci : Array[Int32] = []
  let va : Array[Double] = []
  for i = 0; i < n; i = i + 1 {
    let mut deg = 0.0
    for j = 0; j < n; j = j + 1 {
      deg = deg + adj[i][j]
    }
    for j = 0; j < n; j = j + 1 {
      if j == i {
        ci.push(j)
        va.push(deg)
      } else if adj[i][j] != 0.0 {
        ci.push(j)
        va.push(-adj[i][j])
      }
    }
    rp[i + 1] = ci.length()
  }
  @csr.Csr::new_unchecked(n, n, rp, ci, va)
}

///|
test "lanczos recovers exact largest and smallest eigenvalues of 1D path" {
  let n = 40
  let a = path_dirichlet_laplacian(n)
  let pi = @math.PI
  let res_hi = @eigen.lanczos(
    a,
    3,
    which=@eigen.WhichEigen::LargestAlgebraic,
    max_iter=40,
    tol=1.0e-11,
  )
  inspect(res_hi.converged, content="3")
  for idx = 0; idx < 3; idx = idx + 1 {
    let j = n - idx
    let exact = 2.0 - 2.0 * @math.cos(j.to_double() * pi / (n + 1).to_double())
    inspect(Double::abs(res_hi.values[idx] - exact) < 1.0e-10, content="true")
    inspect(res_hi.residuals[idx] < 1.0e-10, content="true")
  }
  // Check eigenvector orthonormality V^T V = I.
  for i = 0; i < 3; i = i + 1 {
    for j = 0; j < 3; j = j + 1 {
      let target = if i == j { 1.0 } else { 0.0 }
      let ip = @solve.dot(res_hi.vectors[i], res_hi.vectors[j])
      inspect(Double::abs(ip - target) < 1.0e-12, content="true")
    }
  }
  let res_lo = @eigen.lanczos(
    a,
    3,
    which=@eigen.WhichEigen::SmallestAlgebraic,
    max_iter=40,
    tol=1.0e-11,
  )
  inspect(res_lo.converged, content="3")
  for idx = 0; idx < 3; idx = idx + 1 {
    let j = idx + 1
    let exact = 2.0 - 2.0 * @math.cos(j.to_double() * pi / (n + 1).to_double())
    inspect(Double::abs(res_lo.values[idx] - exact) < 1.0e-10, content="true")
    inspect(res_lo.residuals[idx] < 1.0e-10, content="true")
  }
}

///|
test "lanczos recovers smallest eigenvalues of 2D grid Laplacian" {
  let k = 6
  let a = grid_dirichlet_laplacian(k)
  let pi = @math.PI
  let exact : Array[Double] = []
  for p = 1; p <= k; p = p + 1 {
    for q = 1; q <= k; q = q + 1 {
      let lp = 2.0 - 2.0 * @math.cos(p.to_double() * pi / (k + 1).to_double())
      let lq = 2.0 - 2.0 * @math.cos(q.to_double() * pi / (k + 1).to_double())
      exact.push(lp + lq)
    }
  }
  exact.sort()
  let res = @eigen.lanczos(
    a,
    4,
    which=@eigen.WhichEigen::SmallestAlgebraic,
    max_iter=36,
    tol=1.0e-10,
  )
  inspect(res.converged, content="4")
  for i = 0; i < 4; i = i + 1 {
    inspect(Double::abs(res.values[i] - exact[i]) < 1.0e-10, content="true")
  }
}

///|
test "lanczos_shift_invert recovers Fiedler vector and exact communities" {
  let lap = two_community_laplacian()
  let res = @eigen.lanczos_shift_invert(lap, -0.05, 3, max_iter=20, tol=1.0e-11)
  inspect(res.converged, content="3")
  // First eigenvalue is 0 (connected graph).
  inspect(Double::abs(res.values[0]) < 1.0e-10, content="true")
  // Second eigenvalue (Fiedler value) is strictly positive.
  inspect(res.values[1] > 0.1, content="true")
  for i = 0; i < 3; i = i + 1 {
    inspect(res.residuals[i] < 1.0e-10, content="true")
  }
  // Fiedler vector must assign one sign to 0..9 and the opposite sign to 10..19.
  let fv = res.vectors[1]
  let ref_sign = fv[0] > 0.0
  for i = 0; i < 10; i = i + 1 {
    inspect((fv[i] > 0.0) == ref_sign, content="true")
  }
  for i = 10; i < 20; i = i + 1 {
    inspect((fv[i] > 0.0) != ref_sign, content="true")
  }
}

///|
test "power_iteration finds dominant eigenpair" {
  let a = path_dirichlet_laplacian(12)
  let exact = 2.0 - 2.0 * @math.cos(12.0 * @math.PI / 13.0)
  let (lam, v, res, ok) = @eigen.power_iteration(a, max_iter=2000, tol=1.0e-8)
  inspect(ok, content="true")
  inspect(Double::abs(lam - exact) < 1.0e-7, content="true")
  inspect(Double::abs(@solve.norm2(v) - 1.0) < 1.0e-12, content="true")
  inspect(res <= 1.0e-7, content="true")
}

///|
test "lanczos rejects invalid inputs and asymmetric matrices" {
  let asym : @csr.Csr[Double] = @csr.Csr::new(2, 2, [0, 2, 4], [0, 1, 0, 1], [
    3.0, 2.0, 1.0, 4.0,
  ])
  let mut got_asym = false
  try {
    let _ = @eigen.lanczos(asym, 1)
  } catch {
    @err.SparseError::UnsupportedMatrix(_) => got_asym = true
    _ => ()
  }
  inspect(got_asym, content="true")
  let sym : @csr.Csr[Double] = @csr.Csr::new(2, 2, [0, 2, 4], [0, 1, 0, 1], [
    2.0, 1.0, 1.0, 2.0,
  ])
  let mut got_k = false
  try {
    let _ = @eigen.lanczos(sym, 3)
  } catch {
    @err.SparseError::DimensionMismatch(_) => got_k = true
    _ => ()
  }
  inspect(got_k, content="true")
}
