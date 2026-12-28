// Approximate Minimum Degree (AMD) fill-reducing ordering.
//
// Based on the quotient-graph AMD formulation (Amestoy, Davis, Duff 1996;
// Davis, "Direct Methods for Sparse Linear Systems", Ch. 7).
//
// Given a square sparse matrix `A`, we form the symmetric adjacency pattern
// of `A + A^T` (excluding the diagonal) and greedily eliminate the alive
// variable with smallest approximate external degree. When variable `p` is
// eliminated, it turns into an element (clique) connecting all its alive
// neighbours; any older element absorbed into `p` is dropped. Using element
// absorption and approximate external degrees avoids explicitly forming the
// filled graph while achieving near-minimal fill-in for Cholesky and LU.
//
// Permutation convention matches `reverse_cuthill_mckee` and `permute`:
// `perm[old_index] = new_index`.

///|
/// Build deduplicated undirected adjacency lists of `A + A^T` without diagonal.
fn symmetrized_adjacency(
  a : @csr.Csr[Double],
) -> Array[Array[Int32]] raise @err.SparseError {
  let n = a.nrows()
  let rp = a.row_ptr()
  let ci = a.col_idx()
  let deg : Array[Int32] = Array::make(n, 0)
  // First pass: count upper/lower incidences (allowing temporary duplicates).
  for i = 0; i < n; i = i + 1 {
    for k = rp[i]; k < rp[i + 1]; k = k + 1 {
      let j = ci[k]
      if j != i {
        deg[i] = deg[i] + 1
        deg[j] = deg[j] + 1
      }
    }
  }
  let mut total_edges = 0L
  for i = 0; i < n; i = i + 1 {
    total_edges = total_edges + deg[i].to_int64()
  }
  @err.check_workspace_capacity(total_edges + 12L * n.to_int64())
  let adj : Array[Array[Int32]] = Array::makei(n, i => Array(capacity=deg[i]))
  for i = 0; i < n; i = i + 1 {
    for k = rp[i]; k < rp[i + 1]; k = k + 1 {
      let j = ci[k]
      if j != i {
        adj[i].push(j)
        adj[j].push(i)
      }
    }
  }
  // Sort and deduplicate each adjacency list.
  for i = 0; i < n; i = i + 1 {
    let row = adj[i]
    if row.length() > 1 {
      row.sort()
      let mut write = 1
      for read = 1; read < row.length(); read = read + 1 {
        if row[read] != row[write - 1] {
          row[write] = row[read]
          write = write + 1
        }
      }
      row.truncate(write)
    }
  }
  adj
}

///|
/// Push variable `v` into degree bucket `d`, updating `min_deg`.
fn bucket_push(
  head : Array[Int32],
  next : Array[Int32],
  prev : Array[Int32],
  v : Int32,
  d : Int32,
) -> Unit {
  let h = head[d]
  next[v] = h
  prev[v] = -1
  if h >= 0 {
    prev[h] = v
  }
  head[d] = v
}

///|
/// Remove variable `v` from degree bucket `d` in O(1).
fn bucket_remove(
  head : Array[Int32],
  next : Array[Int32],
  prev : Array[Int32],
  v : Int32,
  d : Int32,
) -> Unit {
  let p = prev[v]
  let nx = next[v]
  if p >= 0 {
    next[p] = nx
  } else {
    head[d] = nx
  }
  if nx >= 0 {
    prev[nx] = p
  }
  next[v] = -1
  prev[v] = -1
}

///|
/// Compute an Approximate Minimum Degree (AMD) fill-reducing permutation for
/// a square sparse matrix.
///
/// The pattern is symmetrized (`A + A^T`) so the ordering applies equally well
/// to symmetric Cholesky and non-symmetric LU factorizations.
///
/// Returns `perm` using the convention `perm[old_index] = new_index`, matching
/// `reverse_cuthill_mckee` and `permute`.
pub fn approximate_minimum_degree(
  a : @csr.Csr[Double],
) -> Array[Int32] raise @err.SparseError {
  if a.nrows() != a.ncols() {
    raise @err.SparseError::NotSquare(a.nrows(), a.ncols())
  }
  let n = a.nrows()
  @err.check_sparse_shape(n, n)
  if n == 0 {
    return []
  }
  if n == 1 {
    return [0]
  }
  // Adjacency lists for active variable-variable edges and variable-element edges.
  let adj_v = symmetrized_adjacency(a)
  let adj_e : Array[Array[Int32]] = Array::makei(n, _ => [])
  // Element member lists (only populated for eliminated nodes acting as elements).
  let elem_members : Array[Array[Int32]] = Array::makei(n, _ => [])
  let elem_size : Array[Int32] = Array::make(n, 0)
  let alive : Array[Bool] = Array::make(n, true)
  let absorbed : Array[Bool] = Array::make(n, false)
  // Degree buckets 0..n-1 with intrusive doubly linked lists.
  let deg : Array[Int32] = Array::make(n, 0)
  let head : Array[Int32] = Array::make(n, -1)
  let next : Array[Int32] = Array::make(n, -1)
  let prev : Array[Int32] = Array::make(n, -1)
  let mut min_deg = n - 1
  for i = 0; i < n; i = i + 1 {
    let d = adj_v[i].length()
    deg[i] = d
    if d < min_deg {
      min_deg = d
    }
    bucket_push(head, next, prev, i, d)
  }
  // Reusable scratch arrays stamped per elimination round.
  let mark : Array[Int32] = Array::make(n, 0)
  let w : Array[Int32] = Array::make(n, 0)
  let w_stamp : Array[Int32] = Array::make(n, 0)
  let order : Array[Int32] = Array(capacity=n)
  let mut round = 0
  for step = 0; step < n; step = step + 1 {
    while min_deg < n && head[min_deg] < 0 {
      min_deg = min_deg + 1
    }
    let p = head[min_deg]
    bucket_remove(head, next, prev, p, min_deg)
    alive[p] = false
    order.push(p)
    let remaining = n - 1 - step
    if remaining == 0 {
      break
    }
    round = round + 1
    // Step 1: Collect the new element clique `members` = reach of `p` across
    // direct variable neighbours and active elements containing `p`.
    let members : Array[Int32] = []
    mark[p] = round
    for v in adj_v[p] {
      if alive[v] && mark[v] != round {
        mark[v] = round
        members.push(v)
      }
    }
    for e in adj_e[p] {
      if !absorbed[e] {
        absorbed[e] = true
        for v in elem_members[e] {
          if alive[v] && mark[v] != round {
            mark[v] = round
            members.push(v)
          }
        }
        elem_members[e] = []
        elem_size[e] = 0
      }
    }
    adj_v[p] = []
    adj_e[p] = []
    // Store the new element `p`.
    let p_size = members.length()
    if p_size == 0 {
      continue
    }
    elem_members[p] = members
    elem_size[p] = p_size
    // Step 2: Compute external weights w[e] = |e \ members| for every active
    // element `e` adjacent to any variable in `members`. Also prune absorbed
    // elements and detect elements fully contained in `members` (w[e] == 0).
    let touched_elems : Array[Int32] = []
    for i in members {
      let kept_e : Array[Int32] = Array(capacity=adj_e[i].length() + 1)
      for e in adj_e[i] {
        if !absorbed[e] {
          if w_stamp[e] != round {
            w_stamp[e] = round
            w[e] = elem_size[e] - 1
            touched_elems.push(e)
          } else {
            w[e] = w[e] - 1
          }
          kept_e.push(e)
        }
      }
      adj_e[i] = kept_e
    }
    for e in touched_elems {
      if w[e] <= 0 {
        // Element `e` is a subset of element `p` and is completely absorbed.
        absorbed[e] = true
        elem_members[e] = []
        elem_size[e] = 0
      }
    }
    // Step 3: For each variable `i` in `members`, prune dead/redundant direct
    // edges (edges to vertices already inside element `p`), attach element `p`,
    // and compute the approximate external degree bound.
    let max_possible = remaining - 1
    for i in members {
      let kept_v : Array[Int32] = Array(capacity=adj_v[i].length())
      for v in adj_v[i] {
        // If `v` is in `members`, element `p` now represents the edge (i, v).
        if alive[v] && mark[v] != round {
          kept_v.push(v)
        }
      }
      adj_v[i] = kept_v
      // Prune elements just absorbed in Step 2, sum external weights.
      let final_e : Array[Int32] = Array(capacity=adj_e[i].length() + 1)
      let mut ext_deg = kept_v.length() + (p_size - 1)
      for e in adj_e[i] {
        if !absorbed[e] {
          final_e.push(e)
          ext_deg = ext_deg + w[e]
        }
      }
      final_e.push(p)
      adj_e[i] = final_e
      let new_d = if ext_deg > max_possible {
        max_possible
      } else if ext_deg < 0 {
        0
      } else {
        ext_deg
      }
      let old_d = deg[i]
      if new_d != old_d {
        bucket_remove(head, next, prev, i, old_d)
        deg[i] = new_d
        bucket_push(head, next, prev, i, new_d)
        if new_d < min_deg {
          min_deg = new_d
        }
      }
    }
  }
  let perm : Array[Int32] = Array::make(n, 0)
  for pos = 0; pos < n; pos = pos + 1 {
    perm[order[pos]] = pos
  }
  perm
}

///|
/// Reorder a square sparse matrix by Approximate Minimum Degree (AMD) and
/// return both the reordered matrix and the permutation `perm`
/// (`perm[old] = new`).
pub fn reorder_amd(
  a : @csr.Csr[Double],
) -> (@csr.Csr[Double], Array[Int32]) raise @err.SparseError {
  let perm = approximate_minimum_degree(a)
  (permute(a, perm), perm)
}

///|
/// Apply a permutation to a vector using the convention `perm[old] = new`,
/// so `y[perm[i]] = x[i]`.
pub fn permute_vec(
  x : Array[Double],
  perm : Array[Int32],
) -> Array[Double] raise @err.SparseError {
  let n = x.length()
  if !is_permutation(perm, n) {
    raise @err.SparseError::DimensionMismatch(
      "permute_vec: expected a permutation of length " + n.to_string(),
    )
  }
  let y : Array[Double] = Array::make(n, 0.0)
  for i = 0; i < n; i = i + 1 {
    y[perm[i]] = x[i]
  }
  y
}

///|
/// Invert a permutation on a vector using the convention `perm[old] = new`,
/// so `x[i] = y[perm[i]]`.
pub fn unpermute_vec(
  y : Array[Double],
  perm : Array[Int32],
) -> Array[Double] raise @err.SparseError {
  let n = y.length()
  if !is_permutation(perm, n) {
    raise @err.SparseError::DimensionMismatch(
      "unpermute_vec: expected a permutation of length " + n.to_string(),
    )
  }
  let x : Array[Double] = Array::make(n, 0.0)
  for i = 0; i < n; i = i + 1 {
    x[i] = y[perm[i]]
  }
  x
}
