
import copy
from collections import defaultdict


import numpy as np
from phyloK.alpha_beta_weighting import tree_postorder
from phylokrr.treeio import parseNewickTree, is_leaf, get_adj, get_C, get_APSP


def prune_tree(LP, root):
    """
    In a binary tree, prune a tree in place by removing the leaves and their ancestors 
    and by-passing the ancestors of the leaves to be pruned. 

    LP: list of leaves to be pruned from the tree. Each leaf is a node object.

    returns the new root of the pruned tree. If the original root is pruned, then the new root will be returned.
    """
    # prune species from the tree from scratch
    # define 4 nodes 
    # y = ancestor of the species to be pruned, 
    # x = species to be pruned, 
    # z = sibling of x,
    # q = ancestor of y if y is not the root node, otherwise q = None

    if len(LP) == 0:
        print("No leaves to prune. Returning the original root.")
        return root

    for x in LP:
        y = x.ancestor
        z = y.left if y.right == x else y.right

        # check if y is root or not
        # we go first for non-root node
        if y.ancestor is not None:
            q = y.ancestor
            if q.left == y:
                q.left = z
            else:
                q.right = z

            z.ancestor = q
            z.branch_length += y.branch_length
        else:
            # we go for the case of root node
            # if we y has no ancestors and the right child is not a list (i.e., rooted tree).
            assert not isinstance(z.right, list), "the right child of the root node is a list. We only support rooted trees for now."
            z.ancestor = None
            z.branch_length = 0.0
            root = z

    return root

def clone_nodes(nodes: list) -> tuple:
    """
    Clone a list of nodes and return the new root and the new list of nodes.

    returns:
    --------
    new_root: 
        the root node of the cloned tree.
    new_nodes: 
        the list of nodes in the cloned tree.
    """

    # Pass 1: shallow-copy every node (keeps weights, labels, etc.)
    mapping = {n.index: copy.copy(n) for n in nodes}

    new_root = None
    # Pass 2: remap pointers to the new nodes
    for new in mapping.values():
        # print("new node: ", new)
        # new = mapping[0]

        if not new.ancestor:
            new_root = new
        else:
            new.ancestor = mapping[new.ancestor.index]

        if is_leaf(new):
            continue

        new.left = mapping[new.left.index]
        if isinstance(new.right, list):
            new.right = [mapping[n.index] for n in new.right]
        else:
            new.right = mapping[new.right.index]

    return new_root, [mapping[n.index] for n in nodes]

def get_training_tree(full_nodes, training_leaves):
    """
    from a set of full tree nodes, get the pruned tree with only training leaves.
    
    full_nodes: the list of nodes in the full tree
    training_leaves: list of training leaves

    returns:
    --------
    new_nodes: 
        the list of nodes in the pruned tree
    new_root: 
        the root node of the pruned tree.
    """

    training_leaves_set = set(training_leaves)

    new_root, new_nodes = clone_nodes(full_nodes)
    T_nodes = [ n for n in new_nodes\
                if is_leaf(n) and (n.name not in training_leaves_set) ]
    
    new_root = prune_tree(T_nodes, new_root)
    new_nodes = tree_postorder(new_root)

    return (new_nodes, new_root)

def get_tree_info(new_root, new_nodes):
    """
    get tree infor for fast A^{-1}b computation.
    This is assuming that the tree is pruned, rooted and binary.

    The pruned tree is aim to be the tree with training leaves only.
    
    new_root: the root node of the pruned tree. 
    new_nodes: the list of nodes in the pruned tree

    returns:
    --------
    children: 
        a dictionary where children[n] is a list of the children of node n.
    parent:
        a dictionary where parent[n] is the parent of node n.
    length:
        a dictionary where length[n] is the branch length of node n.
    root:
        the index of the root node.
    leaves:
        a list of the indices of the leaf nodes.
    """
    
    new_nodes = tree_postorder(new_root)
    leaves = [n.index for n in new_nodes if is_leaf(n)]
    len(leaves)

    children = {}
    parent = {}
    length = {}
    root = new_root.index
    leaves = []

    for n in new_nodes:
        if is_leaf(n):
            leaves.append(n.index)
        else:
            children[n.index] = [n.left.index, n.right.index]
            parent[n.left.index] = n.index
            parent[n.right.index] = n.index

        if n == new_root:
            continue

        length[n.index] = n.branch_length

    return children, parent, length, root, leaves


def build_diag_rho_w(children, parent, length, alpha, root):
    """
    Build diagonal entries of the sparse joint precision matrix Q over
    ALL nodes (leaves + internal), for the OU process running along the
    tree with unit stationary variance and per-edge correlation
    rho_e = exp(-alpha * length_e).
    """
    diag = defaultdict(float)
    rho, w = {}, {}
    for v, l in length.items():
        # v,l
        # if v == root:
        #     continue
        r = np.exp( -alpha * l )
        rho[v] = r
        # wv = r / (1 - r**2)
        wv = r / -np.expm1(-2 * alpha * l) 
        w[v] = wv
        # child's own precision contribution
        # diag[v] += 1.0 /(1 - r**2) 
        diag[v] += 1.0 / -np.expm1(-2 * alpha * l) 

        # parent's contribution from this edge
        # diag[parent[v]] += r**2 / (1 - r**2)
        # print(f"v={v}, l={l:.3f}, r={r:.3f}, wv={wv:.3f}, diag[v]={diag[v]:.3f}, diag[parent[v]]={diag[parent[v]]:.3f}")
        # print(f"v={v}, l={l:.3f}, r={r:.3f}, wv={wv:.3f},")
        # print("parent", parent)
        diag[parent[v]] += r**2 / -np.expm1(-2 * alpha * l)  
    
        
    diag[root] += 1.0  # stationary N(0,1) prior at the root
    return diag, rho, w

def solve_A_inv_b(children, parent, length, alpha, root, b, leaves):
    """
    Exact O(n) computation of x = A^{-1} b, where
        A_ij = exp(-alpha * t_ij),   t_ij = tree path length between leaves i,j.

    children : dict node -> list of child nodes
    parent   : dict node -> parent node        (root excluded)
    length   : dict node -> branch length to its parent (root excluded)
    b        : dict leaf -> value
    leaves   : set/list of leaf node ids
    """
    diag, rho, w = build_diag_rho_w(children, parent, length, alpha, root)
    hidden = set(children.keys())  # internal nodes (have children), includes root

    # RHS contribution to hidden nodes from their LEAF children: Q_HL @ b
    d = defaultdict(float)
    for v in leaves:
        d[parent[v]] += -w[v] * b[v]

    # Sub-tree induced on hidden nodes only
    hidden_parent = {u: parent[u] for u in hidden if u != root}
    hidden_children = defaultdict(list)
    for u, p in hidden_parent.items():
        hidden_children[p].append(u)

    # iterative post-order traversal of the hidden sub-tree
    postorder = []
    stack = [(root, False)]
    while stack:
        node, processed = stack.pop()
        if processed:
            postorder.append(node)
        else:
            stack.append((node, True))
            for c in hidden_children[node]:
                stack.append((c, False))

    # ---- Step 3: solve Q_HH z = d via fill-free tree elimination ----
    diag_eff = dict(diag)
    d_eff = dict(d)
    factors = {}
    for u in postorder:
        if u == root:
            continue
        p = hidden_parent[u]
        wu = w[u]
        diag_eff[p] -= wu * wu / diag_eff[u]
        d_eff[p] = d_eff.get(p, 0.0) + wu * d_eff.get(u, 0.0) / diag_eff[u]
        factors[u] = (wu, diag_eff[u], d_eff[u])

    z = {root: d_eff.get(root, 0.0) / diag_eff[root]}
    for u in reversed(postorder):
        if u == root:
            continue
        wu, diagu, du = factors[u]
        z[u] = (du + wu * z[hidden_parent[u]]) / diagu

    # ---- Step 4: x = Q_LL b - Q_LH z  (leaf-level Schur-complement apply) ----
    x = {}
    for v in leaves:
        p = parent[v]
        x[v] = b[v] / (1 - rho[v]**2) + w[v] * z[p]
    return x


# ---------------------------------------------------------------------
# Verification against brute-force dense solve on a random tree
# ---------------------------------------------------------------------
def random_tree(n_leaves, seed=0):
    rng = np.random.default_rng(seed)
    node_id = [0]
    def new_id():
        node_id[0] += 1
        return node_id[0]

    children, parent, length = defaultdict(list), {}, {}

    def build(depth, max_depth):
        nid = new_id()
        if depth >= max_depth or (depth > 1 and rng.random() < 0.35):
            return nid, True  # leaf
        k = rng.integers(2, 3)  # 2 or 3 children -> variable degree
        is_leaf = False
        for _ in range(k):
            cid, _ = build(depth + 1, max_depth)
            l = rng.uniform(0.05, 1.5)
            children[nid].append(cid)
            parent[cid] = nid
            length[cid] = l
        return nid, is_leaf

    root, _ = build(0, 2)
    leaves = [v for v in range(1, node_id[0] + 1) if v not in children]
    return dict(children), parent, length, root, leaves


def patristic_distances(children, parent, length, root, leaves):
    # distance from every node to the root
    depth = {root: 0.0}
    order = [root]
    i = 0
    while i < len(order):
        u = order[i]; i += 1
        for c in children.get(u, []):
            depth[c] = depth[u] + length[c]
            order.append(c)
    t = np.zeros((len(leaves), len(leaves)))
    anc = {}  # ancestor path (as set) for each leaf, for MRCA computation
    def ancestors(v):
        path = []
        while v != root:
            path.append(v)
            v = parent[v]
        path.append(root)
        return path
    paths = {v: ancestors(v) for v in leaves}
    for a, i_ in enumerate(leaves):
        set_i = set(paths[i_])
        for bb, j_ in enumerate(leaves):
            if i_ == j_:
                continue
            # find MRCA
            for node in paths[j_]:
                if node in set_i:
                    mrca = node
                    break
            t[a, bb] = (depth[i_] - depth[mrca]) + (depth[j_] - depth[mrca])
    return t


def get_D_ordered(nodes, leaves):
    """
    get distance matrix ordered by leaves.
    Nodes are ontained from the tree parser parseNewickTree, and leaves are the leaf nodes in the order of X and y.


    Parameters
    ----------
    nodes : list
        list of nodes from the tree parser parseNewickTree
    leaves : list
        list of leaf nodes in the order of X and y


    Returns
    -------
    D : np.ndarray
        distance matrix ordered by leaves, D[i, j] = path length between leaves[i] and leaves[j]
    """
    adj = get_adj(nodes)
    C = get_C(nodes, adj)
    D =  get_APSP(leaves, adj, C) # path lengths between tips, O(n^2)
    
    return D

def parse_tree(newick):
    if not newick.endswith(";"):
        raise ValueError("The tree must be a semicolon-terminated Newick tree")
    try:
        nodes, root = parseNewickTree(newick)
    except (AssertionError, AttributeError, IndexError, TypeError, ValueError) as exc:
        raise ValueError("Could not parse the Newick tree") from exc
    if is_leaf(root) or any(
        not is_leaf(node) and (node.left is None or node.right is None or isinstance(node.right, list))
        for node in nodes
    ):
        raise ValueError("The phylogeny must be a rooted binary tree")
    if any(not np.isfinite(node.branch_length) or node.branch_length < 0 for node in nodes):
        raise ValueError("Tree branch lengths must be finite and nonnegative")
    tips = [node for node in nodes if is_leaf(node)]
    leaves = {node.name: node for node in tips}
    if len(leaves) != len(tips):
        raise ValueError("Each tree tip must have a unique name")
    return nodes, leaves


def tree_tips(leaves, names):
    missing = sorted(set(names).difference(leaves))
    if missing:
        raise ValueError(f"Taxa missing from the tree: {', '.join(missing[:5])}")
    return [leaves[name] for name in names]


def get_scaled_tree(tree_file, names):
    """
    Get the scaled tree from the tree file and the names of the leaves.

    Parameters
    ----------
    tree_file : str
        path to the tree file in Newick format

    names : list
        list of leaf names in the order of X and y

    Returns
    -------
    T : np.ndarray
        distance matrix ordered by leaves, T[i, j] = path length between leaves[i] and leaves[j] scaled by 2 / max(D)

    nodes : list
        list of nodes from the tree parser parseNewickTree
    """
    with open(tree_file, encoding="utf-8-sig") as f:
        nodes, leaves = parse_tree(f.read().strip())
    T = get_D_ordered(nodes, tree_tips(leaves, names))
    diameter = np.max(T)
    if not np.isfinite(diameter) or diameter <= 0:
        raise ValueError("The input taxa must span a finite, positive tree distance")
    T /= diameter
    T *= 2.0
    scale_edges(nodes, 2.0 / diameter)
    
    return T, nodes

def scale_edges(nodes, multiplier):
    """
    Scale the branch lengths of the tree by a multiplier.

    Parameters
    ----------
    nodes : list
        list of nodes from the tree parser parseNewickTree
    multiplier : float
        multiplier to scale the branch lengths

    Returns
    -------
    None
        The function modifies the branch lengths of the nodes in place.
    """
    for node in nodes:
        node.branch_length *= multiplier


# region: mat vec multiplication

def test_mat_vec_mult():
    with open("../examples/test_tree_v7.txt") as f:
        newick = f.readline().strip()

    nodes, root = parseNewickTree(newick)
    leaves = [n for n in nodes if is_leaf(n)]
    n = len(leaves)
    names = [n.name for n in leaves]                 # row order of X, y and T

    # ------------------------------------- 2. circle data and phylogeny-informed split
    D = get_D_ordered(nodes, leaves)
    # height inverse
    hi = 2/np.max(D) 

    T =  D * hi  # rescaled path lengths: r_ij = exp(-alpha t_ij)
    scale_edges(nodes, hi)

    train_idx = np.random.choice(n, size=int(0.3 * n), replace=False)
    test_idx = np.setdiff1d(np.arange(n), train_idx)

    spps_train = np.array(names)[train_idx]

    n = len(spps_train)
    z = len(test_idx)

    spps_test = np.array(names)[test_idx]
    training_leaves_set = set(spps_train)

    row_of = {name: i for i, name in enumerate(spps_train)}
    test_row_of = {name: i for i, name in enumerate(spps_test)}
    # name -> row index 
    #then,  row_of[ name_of[ tree_index ] ] = tree index -> name -> row index.

    # random vector
    V = np.random.normal(size = (n, 3))
    u = 0
    alpha = np.exp(-u)
    # O(n^2 m) result
    import timeit

    def bf():
        T_test_train = T[np.ix_(test_idx, train_idx)]
        Rzn = np.exp(-alpha * T_test_train)
        return Rzn @ V

    res1 = bf()
    a = timeit.timeit(bf, number=500)
    print(f"Time for naive mat vec multiplication: {a:.4f} seconds")

    # id(v)
    def pot():
        L = tree_postorder(root)
        while L:
            v = L.pop()
            if is_leaf(v):
                if v.name in training_leaves_set:
                    v.R = V[row_of[v.name]]
                else:
                    v.R = np.zeros(V.shape[1])

                v.w = np.exp(-alpha * v.branch_length)
                continue

            # l, r  = v.left, v.right
            v.R = v.left.w * v.left.R + v.right.w * v.right.R
            v.w = np.exp(-alpha * v.branch_length)

        res2 = np.empty((z, V.shape[1]))        
        S = [root]
        while S:
            v = S.pop()
            if v == root:
                v.Rp = np.zeros(V.shape[1])
                S.append(v.left)
                S.append(v.right)
                continue
            
            # parent
            # p = v.ancestor
            # sister
            s = v.ancestor.left if v.ancestor.right == v else v.ancestor.right

            # ou correlation for sister and parent
            v.Rp = v.w * ( s.w * s.R + v.ancestor.Rp )
            
            if is_leaf(v):
                #print(v.Rp)
                if v.name not in training_leaves_set:
                    res2[ test_row_of[ v.name ] ] = v.Rp
                continue

            S.append(v.left)
            S.append(v.right)

        return res2

    res2 = pot()
    abs_err = np.max(np.abs(res1 - res2))
    print("max abs error:", abs_err)

    import treeswift as ts
    tree = ts.read_tree_newick("../examples/test_tree_v7.txt")
    tree.scale_edges(hi)
    def pot2():

        for v in tree.traverse_postorder():
            if v.is_leaf():
                if v.label in training_leaves_set:
                    v.R = V[row_of[v.label]]
                else:
                    v.R = np.zeros(V.shape[1])

                v.w = np.exp(-alpha * v.edge_length)
                continue

            l, r  = v.children
            v.R = l.w * l.R + r.w * r.R
            v.w = np.exp(-alpha * v.edge_length) if not v.is_root() else None



        res2 = np.zeros((z, V.shape[1]))
        for v in tree.traverse_preorder():
            if v.is_root():
                v.Rp = np.zeros(V.shape[1])
                continue

            p = v.get_parent()
            # assuming binary tree
            s = p.children[0] if p.children[1] == v else p.children[1]

            v.Rp = v.w * ( s.w * s.R + p.Rp )
            if v.is_leaf():
                if v.label in training_leaves_set:
                    continue
                res2[ test_row_of[ v.label ] ] = v.Rp

        return res2

    res2 = pot2()
    abs_err = np.max(np.abs(res1 - res2))
    print("max abs error for treeswift:", abs_err)
                
    A = timeit.timeit(stmt=pot,globals=globals(), number=500)
    B = timeit.timeit(stmt=pot2,globals=globals(), number=500)

    print(f"Time for phyloK tree traversal: {A:.4f} seconds")
    print(f"Time for treeswift tree traversal: {B:.4f} seconds")
    # print(f"Time for numba tree traversal: {time_numba:.4f} seconds")

# endregion: mat vec multiplication


if __name__ == "__main__":
    test_mat_vec_mult()
    # children, parent, length, root, leaves = random_tree(4, seed=1)
    # alpha = 0.7
    # n = len(leaves)
    # idx = {v: i for i, v in enumerate(leaves)}

    # t = patristic_distances(children, parent, length, root, leaves)
    # A = np.exp(-alpha * t)
    # np.fill_diagonal(A, 1.0)

    # rng = np.random.default_rng(42)
    # b_vec = rng.normal(size=n)
    # b = {leaves[i]: b_vec[i] for i in range(n)}

    # x_fast = solve_A_inv_b(children, parent, length, alpha, root, b, leaves)
    # x_fast_vec = np.array([x_fast[v] for v in leaves])

    # x_brute = np.linalg.solve(A, b_vec)

    # print("n leaves:", n)
    # print("max abs error:", np.max(np.abs(x_fast_vec - x_brute)))
    # print("fast  x[:5]:", x_fast_vec[:5])
    # print("brute x[:5]:", x_brute[:5])
