"""Train phyloK models, predict from saved fits, and perturb simulation trees."""

import argparse
import csv
import pickle
from pathlib import Path

import numpy as np
from phylokrr.treeio import dfs_distances, get_adj, get_C, is_leaf, parseNewickTree

from phyloK import __version__
from phyloK.alpha_beta_weighting import alpha_weighting, split_data_idx
from phyloK.block_cross_validation import k_fold_cv_weigthed
from phyloK.phyloK_v2 import Logistic, Multinomial, PhyloKernel, R_u
from phyloK.tree_perturbation import perturb_trees
from phyloK.tree_solve import get_D_ordered, get_training_tree, scale_edges


MODELS = {"logistic": Logistic, "continuous": PhyloKernel, "multinomial": Multinomial}
PREDICTOR_TYPES = {"continuous", "ordinal", "categorical", "binary"}
MODEL_VERSION = 1


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream, strict=True)
        header = [name.strip() for name in next(reader, ())]
        if not header or "" in header or len(set(header)) != len(header):
            raise ValueError(f"{path} needs unique, nonempty column names")
        rows = []
        for row in reader:
            if not row:
                continue
            if len(row) != len(header):
                raise ValueError(f"{path}, line {reader.line_num}: expected {len(header)} fields")
            rows.append([value.strip() for value in row])
    return header, rows


def read_traits(path, training=False):
    # path = args.input
    # training = True
    header, rows = read_csv(path)
    if not rows or "spps" not in header or (training and "y" not in header):
        required = "spps and y" if training else "spps"
        raise ValueError(f"{path} needs at least one data row and columns {required}")


    columns = {name: np.asarray(values) for name, values in zip(header, zip(*rows))}
    species = columns.pop("spps")
    if "" in species or len(set(species)) != len(species):
        raise ValueError("The spps column must contain unique, nonempty taxon names")
    
    return species, columns.pop("y", None), columns


def read_types(path, predictors):
    if path is None:
        return {}

    # path = args.types
    header, rows = read_csv(path)
    if set(header) != {"column", "type"}:
        raise ValueError("The types CSV must have column and type headers")
    
    types = {}
    for row in rows:
        # row
        column, kind = row[header.index("column")], row[header.index("type")].lower()
        if column not in predictors or column in types or kind not in PREDICTOR_TYPES:
            raise ValueError(f"Invalid or repeated predictor type for {column!r}: {kind!r}")
        types[column] = kind
    return types


def numeric_values(values, column):
    try:
        numbers = values.astype(float)
    except ValueError as exc:
        raise ValueError(f"Column {column!r} must contain finite numeric values") from exc
    if not np.isfinite(numbers).all():
        raise ValueError(f"Column {column!r} must contain finite numeric values")
    return numbers


def fit_preprocessing(columns, types, train_idx):
    """
    Fit preprocessing parameters for each predictor column using the training taxa.

    columns: dict of {name: array of values}
    types: dict of {name: type} with type in {"continuous", "ordinal", "categorical", "binary"}
    train_idx: indices of the training taxa

    Returns a dict of {name: mean, scale} for continuous predictors and {name: levels} for categorical/binary predictors.
    
    """
    preprocessing = {}
    for name, column in columns.items():
        values = column[train_idx]
        kind = types.get(name, "continuous")
        if kind in {"binary", "categorical"}:
            levels = sorted(set(values))
            if "" in levels or (kind == "binary" and len(levels) > 2):
                raise ValueError(f"Invalid {kind} values in predictor {name!r}")
            preprocessing[name] = {"levels": levels}
        else:
            values = numeric_values(values, name)
            preprocessing[name] = {"mean": float(values.mean()), "scale": float(values.std()) or 1.0}
    return preprocessing


def transform_predictors(columns, preprocessing):
    """
    Transform predictor columns using the fitted preprocessing parameters.

    Columns: dict of {name: array of values}
    Preprocessing: dict of {name: mean, scale} for continuous predictors and {name: levels} for categorical/binary predictors.


    It generates X matrix with normalized values for continous predictors and one-hot encoded values 
    for categorical/binary predictors.
    """
    blocks = []
    for name, encoding in preprocessing.items():
        # name, encoding
        if name not in columns:
            raise ValueError(f"Missing predictor column {name!r}")
        
        values = columns[name]
        if "levels" in encoding:
            if "" in values:
                raise ValueError(f"Missing categorical values in predictor {name!r}")

            # one-hot encode categorical/binary predictors
            blocks.append(values[:, None] == np.asarray(encoding["levels"]))

        else:
            numbers = numeric_values(values, name)
            blocks.append((numbers - encoding["mean"]) / encoding["scale"])

    return np.column_stack(blocks).astype(float)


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


def partition(y, species, newick, args):
    labeled = y != ""
    
    if args.split == "missing" or (args.split == "auto" and not labeled.all()):
        return np.flatnonzero(labeled), np.flatnonzero(~labeled)
    
    if not labeled.all():
        raise ValueError("Use --split missing or --split auto when responses are blank")
    
    test_count = int(args.test_fraction * len(species))

    if test_count == 0:
        raise ValueError("The tree split would hold out zero taxa. Use a larger --test-fraction or --split missing")
    
    weights = alpha_weighting(newick, alpha=args.split_weight, tol=1e-15)
    weights = np.array([weights[name] for name in species])
    weights /= weights.sum()
    holdout, train = split_data_idx(test_count, weights, np.random.default_rng(args.seed))

    return np.sort(train), np.sort(holdout)


def encode_response(y, train_idx, regression):

    # args.regression = 'logistic'
    # regression  = args.regression

    if regression == "continuous":
        labeled = y != ""
        values = np.empty(len(y))
        values[labeled] = numeric_values(y[labeled], "y")
        return values[train_idx], []

    
    labels = sorted(set(y[train_idx]))

    if (regression == "logistic" and len(labels) != 2) or len(labels) < 2:
        raise ValueError(f"Training requires {'exactly' if regression == 'logistic' else 'at least'} two response classes")

    # Check if there exist a label that only present on the test set.
    missing = sorted(set(y).difference(labels, {""}))
    if missing:
        raise ValueError(f"Classes missing from the training split: {', '.join(missing)}. Try another split seed or fraction")
    
    indicators = (y[train_idx, None] == np.asarray(labels)).astype(float)

    return (indicators[:, 1] if regression == "logistic" else indicators), labels


def check_output_path(path, inputs):
    if any(source is not None and path.resolve() == source.resolve() for source in inputs):
        raise ValueError("The output path must be different from the input paths")


def train(args):
    # args = argparse.Namespace()  # copy to allow mutation
    # args.input = Path("../examples/cli_demo/traits.csv")
    # args.tree = Path("../examples/cli_demo/taxa.nwk")
    # args.types = Path("../examples/cli_demo/predictor_types.csv")

    
    species, y, columns = read_traits(args.input, training=True)
    if not columns:
        raise ValueError("Supply at least one predictor column")
    
    newick = args.tree.read_text(encoding="utf-8-sig").strip()
    nodes, leaves = parse_tree(newick)
    tips = tree_tips(leaves, species)
    train_idx, holdout_idx = partition(y, species, newick, args)
    # train_idx, holdout_idx = np.flatnonzero(labeled), np.flatnonzero(~labeled)

    if len(train_idx) < 2:
        raise ValueError("Supply at least two training taxa with observed responses")

    
    y_train, labels = encode_response(y, train_idx, args.regression)

    preprocessing = fit_preprocessing(columns, read_types(args.types, columns), train_idx)

    X_train = transform_predictors({name: values[train_idx] for name, values in columns.items()}, preprocessing)

    distances = get_D_ordered(nodes, tips)
    diameter = distances.max()
    if diameter <= 0 or not np.isfinite(diameter):
        raise ValueError("The input taxa must span a finite, positive tree distance")
    multiplier = 2.0 / diameter
    T_train = distances[np.ix_(train_idx, train_idx)] * multiplier
    del distances

    model = MODELS[args.regression](tol=args.tol, max_iter=args.max_iter)
    model.memory_qn = len(train_idx)
    if args.lam is not None and args.gamma is not None:
        best = {"lam": args.lam, "gamma": args.gamma}
    else:
        if len(train_idx) < 3:
            raise ValueError("Cross-validation needs at least three training taxa. Supply both --lam and --gamma to skip it")
        grid = {
            "lam": [args.lam] if args.lam is not None else np.logspace(-12, 3, 100, base=2),
            "gamma": [args.gamma] if args.gamma is not None else np.logspace(-15, 4, 100, base=2),
        }
        best = k_fold_cv_weigthed(
            X_train, y_train, T_train, model, np.full(len(train_idx), 1 / len(train_idx)),
            grid, folds=min(args.folds, len(train_idx)), sample=args.sample, cores=args.cores,
            seed=args.seed, verbose=False, metric="rmse" if args.regression == "continuous" else "log_loss",
        )
    model.set_params(**best)
    
    model.do_agop = not args.no_agop
    model.agop_exclude_identity = True
    model.agop_diag = True    

    model.fit(X_train, y_train, T_train)



    metadata = {
        "version": MODEL_VERSION, "regression": args.regression, "labels": labels,
        "preprocessing": preprocessing, "newick": newick, "distance_multiplier": multiplier,
        "train_species": species[train_idx].tolist(), "holdout_species": species[holdout_idx].tolist(),
        "params": {name: float(value) for name, value in best.items()}, "psc": float(model.psc),
    }
    check_output_path(args.out, (args.input, args.tree, args.types))
    with args.out.open("wb") as stream:
        pickle.dump({"metadata": metadata, "X": model.X, "y": model.y,
                     "alpha": model.alpha, "f_curr": model.f_curr,
                     "M": np.empty(0) if model.M is None else model.M},
                    stream, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"Saved {args.regression} model to {args.out} ({len(train_idx)} training, {len(holdout_idx)} held out)")


def infer(args):
    with args.model.open("rb") as stream:
        state = pickle.load(stream)
    metadata = state["metadata"]
    if metadata.get("version") != MODEL_VERSION:
        raise ValueError("Unsupported phyloK model file version")
    regression = metadata["regression"]
    model = MODELS[regression]()
    model.set_params(**metadata["params"])
    model.psc = metadata["psc"]
    model.X, model.y = state["X"], state["y"]
    model.alpha, model.f_curr = state["alpha"], state["f_curr"]
    metric = state["M"]
    model.M = metric if metric.size else None

    species, y, columns = read_traits(args.input)
    if args.holdout:
        keep = np.isin(species, metadata["holdout_species"])
        if not keep.any():
            raise ValueError("No saved holdout taxa were found in the input CSV")
        species, y = species[keep], None if y is None else y[keep]
        columns = {name: values[keep] for name, values in columns.items()}
    X = transform_predictors(columns, metadata["preprocessing"])

    nodes, leaves = parse_tree(metadata["newick"])
    train_names = metadata["train_species"]
    multiplier = metadata["distance_multiplier"]
    saved_tips = tree_tips(leaves, train_names)
    if args.tree is not None:
        query_nodes, query_leaves = parse_tree(args.tree.read_text(encoding="utf-8-sig").strip())
        reference = get_D_ordered(nodes, saved_tips)
        replacement = get_D_ordered(query_nodes, tree_tips(query_leaves, train_names))
        if not np.allclose(reference, replacement, rtol=1e-6, atol=1e-9):
            raise ValueError("The inference tree must preserve distances among the training taxa")
    else:
        query_nodes, query_leaves = nodes, leaves
    training_tips = tree_tips(query_leaves, train_names)
    query_tips = tree_tips(query_leaves, species)
    adj = get_adj(query_nodes)
    edges = get_C(query_nodes, adj)
    T = np.empty((len(query_tips), len(training_tips)))
    for row, tip in enumerate(query_tips):
        distances = dfs_distances(adj, tip, edges)
        T[row] = [distances[target] for target in training_tips]
    T *= multiplier

    model.do_corr = not args.no_correction


    if model.do_corr:
        # The recursive solver requires positive edges on the pruned training tree.
        training_tree = get_training_tree(nodes, train_names)
        if all(node.branch_length > 0 for node in training_tree[0] if node.ancestor is not None):
            scale_edges(training_tree[0], multiplier)
            model.set_training_tree(training_tree, train_names)
        else:
            model.Rnn = R_u(get_D_ordered(nodes, saved_tips) * multiplier, model.psc)

    labels = metadata["labels"]
    if labels:
        probabilities = model.predict_proba(X, T)
        if regression == "logistic":
            classes = (probabilities >= 0.5).astype(int)
            probabilities = np.column_stack((1 - probabilities, probabilities))
        else:
            classes = probabilities.argmax(axis=1)
        predictions = np.asarray(labels)[classes]
    else:
        predictions = model.predict(X, T)
        probabilities = np.empty((len(species), 0))
    if not np.isfinite(probabilities).all() or (not labels and not np.isfinite(predictions).all()):
        raise ValueError("The model produced nonfinite predictions")

    header = ["spps", "prediction"] + [f"probability_{label}" for label in labels]
    check_output_path(args.out, (args.input, args.model, args.tree))
    with args.out.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(header + (["y"] if y is not None else []))
        for i, (name, prediction, probs) in enumerate(zip(species, predictions, probabilities)):
            writer.writerow([name, prediction, *probs] + ([y[i]] if y is not None else []))
    print(f"Wrote predictions for {len(species)} taxa to {args.out}")

def read_newick_files(paths):
    for path in paths:
        with path.open(encoding="utf-8-sig") as stream:
            for line in stream:
                tree = line.strip()
                if tree and not tree.startswith("#"):
                    yield tree

def perturb(args):
    trees = perturb_trees(read_newick_files(args.input), spr_moves=args.spr_moves,
                          branch_variance=args.branch_variance, seed=args.seed)
    check_output_path(args.out, args.input)
    first = next(trees, None)
    if first is None:
        raise ValueError("No input trees found")
    count = 1
    with args.out.open("w", encoding="utf-8") as output:
        output.write(first + "\n")
        for count, tree in enumerate(trees, 2):
            output.write(tree + "\n")
    print(f"Wrote {count} perturbed trees to {args.out}")

def main(argv=None):
    parser = argparse.ArgumentParser(prog="phylok", description=__doc__)
    parser.add_argument("-V", "--version", action="version", version=f"%(prog)s {__version__}")
    commands = parser.add_subparsers(dest="command", required=True)
    training = commands.add_parser("train", help="Train and save a model")
    prediction = commands.add_parser("infer", help="Predict traits from a saved model")
    perturbation = commands.add_parser("perturb-trees", help="Add error to rooted binary Newick trees")
    for command in (training, prediction):
        command.add_argument("--in", dest="input", type=Path, required=True, help="Input trait CSV")
        command.add_argument("--out", type=Path, required=True, help="Output file")
    training.add_argument("--tree", type=Path, required=True, help="Rooted binary Newick tree")
    training.add_argument("--regression", choices=MODELS, default="logistic")
    training.add_argument("--types", type=Path, help="Predictor  metadata CSV with column and type headers")
    training.add_argument("--split", choices=("auto", "tree", "missing"), default="auto",
                          help="Auto holds out blank responses when present and uses a tree split otherwise")
    training.add_argument("--split-weight", type=float, default=2.0, help="Tree sampling exponent (default: 2)")
    training.add_argument("--test-fraction", type=float, default=0.5, help="Fraction held out by tree split (default: 0.5)")
    training.add_argument("--folds", type=int, default=5, help="Number of CV folds (default: 5)")
    training.add_argument("--sample", type=int, default=100, help="Number of CV candidates (default: 100)")
    training.add_argument("--cores", type=int, default=5, help="Number of CV workers (default: 5)")
    training.add_argument("--seed", type=int, default=12038)
    training.add_argument("--max-iter", type=int, default=100)
    training.add_argument("--tol", type=float, default=1e-6)
    training.add_argument("--lam", type=float, help="Fix regularization. Supply both --lam and --gamma to skip CV")
    training.add_argument("--gamma", type=float, help="Fix the RBF kernel bandwidth parameter")
    training.add_argument("--no-agop", action="store_true", help="Skip feature reweighting")
    prediction.add_argument("--model", type=Path, required=True, help="Model file from phylok train")
    prediction.add_argument("--tree", type=Path, help="Newick tree including training and query taxa")
    prediction.add_argument("--holdout", action="store_true", help="Predict only taxa held out at training")
    prediction.add_argument("--no-correction", action="store_true", help="Skip the residual prediction correction")
    perturbation.add_argument("--in", dest="input", type=Path, nargs="+", required=True,
                              help="Newick files with one tree per line")
    perturbation.add_argument("--out", type=Path, required=True, help="Output Newick file")
    perturbation.add_argument("--spr-moves", type=int, default=0, help="Number of SPR moves per tree")
    perturbation.add_argument("--branch-variance", type=float, default=0.0,
                              help="Displacement variance as a multiple of the squared parent edge length")
    perturbation.add_argument("--seed", type=int, help="Seed for reproducible perturbations")
    args = parser.parse_args(argv)

    if args.command == "train":
        if args.folds < 2 or min(args.sample, args.cores, args.max_iter) < 1:
            parser.error("Use at least two folds and positive sample, cores, and max-iter values")
        if not 0 <= args.seed < 2**32 or not 0 < args.test_fraction < 1:
            parser.error("Use a seed in [0, 2**32) and a test fraction strictly between zero and one")
        if any(value is not None and (not np.isfinite(value) or value <= 0)
               for value in (args.split_weight, args.tol, args.lam, args.gamma)):
            parser.error("Split weight, tolerance, lambda, and gamma must be finite and positive")
    try:
        {"train": train, "infer": infer, "perturb-trees": perturb}[args.command](args)
    except (OSError, EOFError, KeyError, TypeError, ValueError, csv.Error,
            pickle.UnpicklingError, np.linalg.LinAlgError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
