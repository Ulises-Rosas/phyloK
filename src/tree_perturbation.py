"""Add topology and branch-length error to rooted binary Newick trees."""

import math
import operator
import random

from phylokrr.treeio import is_leaf, make_node_info, myNode, parseNewickTree


def _preorder(root):
    pending = [root]
    while pending:
        node = pending.pop()
        yield node
        if not is_leaf(node):
            pending.extend((node.right, node.left))


def _eligible_sources(root):
    counts = {}
    nodes = list(_preorder(root))
    for node in reversed(nodes):
        counts[node] = 1 if is_leaf(node) else counts[node.left] + counts[node.right]
    return [node for node in nodes if 2 * counts[node] < counts[root]]


def _destinations(source, sibling):
    """Return candidate edge endpoints and inverse distances before pruning."""
    parent = source.ancestor
    targets, weights = [], []
    pending = [(parent, source, 1)]
    while pending:
        node, previous, distance = pending.pop()
        # Reusing the suppression edge would restore the original topology.
        if node.ancestor is not None and node is not parent and node is not sibling:
            targets.append(node)
            weights.append(1 / distance)
        for neighbor in (node.ancestor, node.right, node.left):
            if neighbor is not None and neighbor is not previous:
                pending.append((neighbor, node, distance + 1))
    return targets, weights


def _replace_child(parent, old, new):
    if parent.left is old:
        parent.left = new
    else:
        parent.right = new
    new.ancestor = parent


def _spr(root, rng):
    source = rng.choice(_eligible_sources(root))
    parent = source.ancestor
    sibling = parent.right if parent.left is source else parent.left
    targets, weights = _destinations(source, sibling)
    target = rng.choices(targets, weights=weights)[0]

    if parent is root:
        root = sibling
        root.ancestor = None
        root.branch_length = parent.branch_length
    else:
        _replace_child(parent.ancestor, parent, sibling)
        sibling.branch_length += parent.branch_length

    # Insert a new ancestor at the midpoint of the destination edge.
    half = target.branch_length / 2
    graft = myNode(left=target, right=source, branch_length=half)
    _replace_child(target.ancestor, target, graft)
    target.ancestor = source.ancestor = graft
    target.branch_length -= half
    return root


def _draw_displacement(rng, parent_length, child_length, sd):
    # On a narrow interval use a uniform envelope for the same truncated normal.
    # This keeps rejection sampling efficient even for very large variances.
    if max(parent_length, child_length) <= sd:
        while True:
            fraction = rng.random()
            delta = fraction * child_length - (1 - fraction) * parent_length
            if rng.random() <= math.exp(-0.5 * (delta / sd) ** 2):
                return delta
    while True:
        delta = rng.gauss(0, sd)
        if -parent_length <= delta <= child_length:
            return delta


def _jitter(root, relative_sd, rng):
    for node in _preorder(root):
        if is_leaf(node):
            continue
        child_length = min(node.left.branch_length, node.right.branch_length)
        if node is root:
            scale = node.left.branch_length / 2 + node.right.branch_length / 2
            parent_length = math.inf
        else:
            scale = parent_length = node.branch_length
        sd = relative_sd * scale
        if not math.isfinite(sd):
            raise ValueError("Branch variance is too large for these branch lengths")
        if sd == 0:
            continue
        delta = _draw_displacement(rng, parent_length, child_length, sd)
        if node is not root:
            node.branch_length += delta
        node.left.branch_length -= delta
        node.right.branch_length -= delta


def _read_tree(newick):
    if not newick.startswith("(") or not newick.endswith(";"):
        raise ValueError("Expected a semicolon-terminated rooted binary Newick tree")
    try:
        nodes, root = parseNewickTree(newick)
    except (AssertionError, AttributeError, IndexError, TypeError, ValueError) as exc:
        raise ValueError("Could not parse the Newick tree") from exc
    tips = [node.name for node in nodes if is_leaf(node)]
    if (len(nodes) != 2 * len(tips) - 1 or len(nodes) - len(tips) != newick.count("(")
            or any(node.hybrid or (not is_leaf(node) and
                   (node.left is None or node.right is None or isinstance(node.right, list)))
                   for node in nodes)):
        raise ValueError("Expected a rooted binary tree")
    if not all(tips) or len(tips) != len(set(tips)):
        raise ValueError("Each tree tip must have a unique, nonempty name")
    if any(not math.isfinite(node.branch_length) or node.branch_length < 0 for node in nodes):
        raise ValueError("Tree branch lengths must be finite and nonnegative")
    return root, len(tips)


def _write_tree(root):
    parts, pending = [], [root]
    while pending:
        item = pending.pop()
        if isinstance(item, str):
            parts.append(item)
            continue
        if not math.isfinite(item.branch_length):
            raise ValueError("Perturbation produced a nonfinite branch length")
        info = make_node_info(item)
        if item is root and not (item.branch_length or item.support or item.gamma != 1):
            info = item.label
        if is_leaf(item):
            parts.extend((item.name, info))
        else:
            parts.append("(")
            pending.extend((")" + info, item.right, ",", item.left))
    return "".join(parts) + ";"


def perturb_trees(trees, *, spr_moves=0, branch_variance=0.0, seed=None):
    """Yield perturbed Newick strings from a string or an iterable of strings.

    Perform exactly spr_moves rooted SPR moves per tree. For each move, choose
    uniformly among clades with strictly fewer than half the tips, including
    individual tips. Weight feasible destination edges by inverse unit-edge
    distance from the clade root to the distal endpoint before pruning.

    After SPR, visit internal nodes from root to tips. The Gaussian
    displacement proposal has variance branch_variance times the square of
    the current parent edge length. Redraw moves that cross a parent or child.
    For the root, use the mean of its child edge lengths as the scale.
    Tip positions are held fixed, so root motion shifts all tip depths equally.
    """
    if operator.index(spr_moves) < 0:
        raise ValueError("The number of SPR moves must be nonnegative")
    if not math.isfinite(branch_variance) or branch_variance < 0:
        raise ValueError("Branch variance must be finite and nonnegative")
    relative_sd = math.sqrt(branch_variance)
    rng = random.Random(seed)
    if isinstance(trees, str):
        trees = (trees,)
    for index, newick in enumerate(trees, 1):
        newick = newick.strip()
        try:
            root, ntips = _read_tree(newick)
            if spr_moves and ntips < 3:
                raise ValueError("SPR requires at least three tips")
            for _ in range(spr_moves):
                root = _spr(root, rng)
            if relative_sd:
                _jitter(root, relative_sd, rng)
            result = _write_tree(root) if spr_moves or relative_sd else newick
        except ValueError as exc:
            raise ValueError(f"Tree {index}: {exc}") from exc
        yield result
