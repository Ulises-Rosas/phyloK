"""Train phyloK models, predict from saved fits, and impute missing traits."""

import argparse
import csv
import pickle
from pathlib import Path

import numpy as np
from phylokrr.treeio import dfs_distances, get_adj, get_C

from phyloK import __version__
from phyloK.alpha_beta_weighting import alpha_weighting, split_data_idx
from phyloK.block_cross_validation import k_fold_cv_weigthed
from phyloK.phyloK_v2 import Logistic, Multinomial, PhyloKernel, R_u
from phyloK.imputation import impute, validation_split
from phyloK.imputation_cli import add_imputation_arguments, float_argument, imputation_options
from phyloK.tree_solve import get_D_ordered, get_training_tree, parse_tree, scale_edges, tree_tips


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


def read_matrix(path, *, allow_species=False):
    """
    Read a CSV matrix of taxa and traits, returning the header, species names, and columns.

    Returns:
        header: list of column names
        id_column: name of the species column
        species: array of species names
        columns: dict of {column name: array of values}
    """
    # path = args.input
    header, rows = read_csv(path)
    id_column = "species" if allow_species and "spps" not in header else "spps"
    if not rows or id_column not in header:
        raise ValueError(f"{path} needs at least one data row and a spps column")

    # col name: values
    columns = {name: np.asarray(values) for name, values in zip(header, zip(*rows))}

    # take out species names
    species = columns.pop(id_column)

    if "" in species or len(set(species)) != len(species):
        raise ValueError(f"The {id_column} column must contain unique, nonempty taxon names")

    """
    This is a test example of the expected input format:
    header = ['spps', 'wing_length', 'habitat', 'y']
    id_column = 'spps'
    species = np.array(['Taxon_01', 'Taxon_02', 'Taxon_03', 'Taxon_04', 'Taxon_05',
       'Taxon_06', 'Taxon_07', 'Taxon_08', 'Taxon_09', 'Taxon_10',
       'Taxon_11', 'Taxon_12', 'Taxon_13', 'Taxon_14', 'Taxon_15',
       'Taxon_16'], dtype='<U8')
    columns =  {'wing_length': np.array(['12.5', '11.9', '13.1', '12.2', '9.8', '10.2', '10.7', '10.1',
                        '13.4', '12.8', '12.0', '12.4', '9.4', '10.5', '9.9', '10.3'], dtype='<U4'),
                'habitat': np.array(['forest', 'forest', 'coast', 'coast', 'coast', 'coast', 'forest',
                        'forest', 'coast', 'forest', 'forest', 'coast', 'forest', 'coast',
                        'forest', 'coast'], dtype='<U6'),
                'y': np.array(['carnivore', 'carnivore', 'carnivore', '', 'herbivore',
                        'herbivore', 'herbivore', 'herbivore', 'carnivore', 'carnivore',
                        'carnivore', 'carnivore', 'herbivore', 'herbivore', 'herbivore',
                        ''], dtype='<U9')}
    """    
    
    return header, id_column, species, columns


def read_traits(path, training=False):
    """
    Read a CSV matrix of taxa and traits, returning the species names, response values, and predictor columns.

    Returns:
        species: array of species names
        y: array of response values (or None if not present)
        columns: dict of {column name: array of values}
            where the response column 'y' is removed from columns and returned separately.
    """
    _, _, species, columns = read_matrix(path)
    if training and "y" not in columns:
        raise ValueError(f"{path} needs a y column for training")
    # columns.pop("y", None) will remove the 'y' column from columns and return its value if it exists,
    # otherwise it returns None.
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


def tree_weights(newick, species, split_weight):
    weights = alpha_weighting(newick, alpha=split_weight, tol=1e-15)
    return np.array([weights[name] for name in species])


def partition(y, species, newick, args):
    labeled = y != ""
    
    if args.split == "missing" or (args.split == "auto" and not labeled.all()):
        return np.flatnonzero(labeled), np.flatnonzero(~labeled)
    
    if not labeled.all():
        raise ValueError("Use --split missing or --split auto when responses are blank")
    
    test_count = int(args.test_fraction * len(species))

    if test_count == 0:
        raise ValueError("The tree split would hold out zero taxa. Use a larger --test-fraction or --split missing")
    
    weights = tree_weights(newick, species, args.split_weight)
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


def encode_imputation_columns(columns, types, nan_char):
    """Map each input trait to one numeric column or a joint one-hot block.

    The comments follow four taxa in input order, with nan_char="".
    Each column is a NumPy array of strings.

    >>> columns = {"mass": np.array(["12", "", "8", "10", "12"]),
    ...            "habitat": np.array(["forest", "coast", "", "forest", "desert"]),
    ...            "flies": np.array(["yes", "no", "yes", "", "yes"])}
    >>> types = {"habitat": "categorical", "flies": "binary"}
    >>> X, groups, var_types, levels = encode_imputation_columns(columns, types, "")
    >>> X
     array([[12.,  0.,  0.,  1.,  1.],
            [nan,  1.,  0.,  0.,  0.],
            [ 8., nan, nan, nan,  1.],
            [10.,  0.,  0.,  1., nan],
            [12.,  0.,  1.,  0.,  1.]])
    >>> groups
    {'mass': (0,), 'habitat': (1, 2, 3), 'flies': (4,)}
    >>> var_types
    {(0,): 'continuous', (1, 2, 3): 'multinomial', (4,): 'logistic'}
    >>> levels
    {'habitat': ['coast', 'desert', 'forest'], 'flies': ['no', 'yes']}
    """
    # 1. Collect one numeric block per trait. The dictionaries track where
    # each block goes, which model fits it, and how to recover its labels.
    blocks, groups, var_types, levels = [], {}, {}, {}
    # start is the next available column index in X.
    start = 0
    for name, values in columns.items():
        # name = 'habitat'
        # values = columns[name]

        # 2. Use the declared type. An unlisted trait such as mass is continuous.
        kind = types.get(name, "continuous")
        # 3. Encode only observed rows. For habitat the mask is
        # [True, True, False, True]. At least one taxon must supply a value.
        observed = values != nan_char
        if not observed.any():
            raise ValueError(f"Trait {name!r} has no observed values")
            
        if kind in ("categorical", "binary"):
            # 4a. np.unique sorts the labels and gives each observation its
            # index in that list. For habitat, labels = ["coast", "forest"]
            # and codes = [1, 0, 1]. Thus labels[codes] recovers values[observed].

            # or in the case of habitat it encoded as 
            # codes = [2, 0, 2, 1] and labels = ['coast', 'desert', 'forest']
            # codes essentially gives numeric values for each unique label in the observed values.
            # for instance: 
            # observation 1:  2 ('forest'), 
            # observation 2:  0 ('coast'), 
            # observation 3:  2 ('forest'), 
            # observation 4:  1 ('desert').
            labels, codes = np.unique(values[observed], return_inverse=True)

            # An empty label can reach here if nan_char is a different token.
            # A binary trait can have at most two distinct observed labels.
            if "" in labels or (kind == "binary" and len(labels) > 2):
                raise ValueError(f"Invalid {kind} values in trait {name!r}")
            # Save the label order so completed_columns can decode predictions.
            levels[name] = labels.tolist()
            if kind == "binary" or len(labels) == 1:
                # For flies, "no" maps to 0 and "yes" to 1. Adding an axis
                # turns [1, 0, 1] into a single column [[1], [0], [1]].
                # A trait with only one observed label gets all zeros.
                kind = "logistic"
                encoded = codes[:, None]
            else:
                # Compare each code with every label index to get one-hot rows.
                # np.arange(len(labels)) creates a vector of [0, 1, ..., k-1] for k labels. 
                # and codes[:, None] is vector that has index for each label.
                # For instance if codes = [2, 0, 2, 1] and len(labels) = 3, 
                # [[2],  ==   [0, 1, 2] => [False, False, True]
                #  [0],  ==   [0, 1, 2] => [True, False, False]
                #  [2],  ==   [0, 1, 2] => [False, False, True]
                #  [1]]  ==   [0, 1, 2] => [False, True, False]

                kind = "multinomial"
                encoded = (codes[:, None] == np.arange(len(labels)))
        else:
            # 4b. Parse continuous and ordinal values as finite numbers.
            # The observed mass values become [[12.], [8.], [10.]].
            encoded = numeric_values(values[observed], name)[:, None]
        # 5. Restore the original row positions. Start with NaN everywhere
        # and fill only observed rows, converting Boolean indicators to floats.
        # The third taxon's missing habitat remains [NaN, NaN].
        width = encoded.shape[1]
        block = np.full((len(values), width), np.nan)
        block[observed] = encoded
        blocks.append(block)
        # 6. Register the whole block as one prediction target. After mass,
        # start = 1 and habitat has width 2, so its group is (1, 2).
        # The next trait, flies, starts at column 3.
        groups[name] = tuple(range(start, start + width))
        var_types[groups[name]] = kind
        start += width
    # 7. Join blocks side by side, keeping one row per taxon. The example
    # has four columns in order: mass, coast, forest, and flies.
    return np.column_stack(blocks), groups, var_types, levels


def completed_columns(columns, fitted, groups, var_types, levels, nan_char):
    """Restore original labels and fill only the cells marked missing."""

    # print("fitted: ", fitted, flush=True)
    result = {}
    for name, values in columns.items():
        cols = groups[name]
        kind = var_types[cols]
        missing = values == nan_char
        output = values.astype(object)
        predictions = fitted[np.ix_(missing, cols)]
        if kind == "multinomial":
            output[missing] = np.asarray(levels[name])[predictions.argmax(axis=1)]
        elif kind == "logistic":
            labels = np.asarray(levels[name])
            codes = (predictions[:, 0] >= 0.5).astype(int)
            output[missing] = labels[np.minimum(codes, len(labels) - 1)]
        elif kind == "ordinal":
            observed, indices = np.unique(values[~missing].astype(float), return_index=True)
            closest = np.abs(predictions - observed).argmin(axis=1)
            output[missing] = values[~missing][indices[closest]]
        else:
            output[missing] = predictions[:, 0]
        result[name] = output
    return result


def impute_csv(args):
    """Write the completed table and a matching pickle of fitted values and diagnostics."""
    csv_path = args.out if args.out.suffix else args.out.with_suffix(".csv")
    pickle_path = csv_path.with_suffix(".pkl")
    inputs = (args.input, args.types, args.tree)
    check_output_path(csv_path, inputs)
    check_output_path(pickle_path, (*inputs, csv_path))
    header, id_column, species, columns = read_matrix(args.input, allow_species=True)
    if not columns:
        raise ValueError("Supply at least one trait column")
    types = read_types(args.types, columns)
    matrix, groups, var_types, levels = encode_imputation_columns(columns, types, args.nan_char)
    print("Vartypes:", var_types.items(), flush=True)
    targets = val_idx = None
    if args.test_fraction:
        newick = args.tree.read_text(encoding="utf-8-sig").strip()
        _, leaves = parse_tree(newick)
        tree_tips(leaves, species)
        weights = tree_weights(newick, species, args.split_weight)
        targets, val_idx = validation_split(matrix, var_types, weights, args.test_fraction, args.seed)
        if not args.quiet:
            count = sum(map(len, val_idx.values()))
            print(f"Held out {count} observed values across {len(val_idx)} traits for validation.", flush=True)
    fitted, monitor, errors = impute(
        matrix, X_val=targets, val_idx=val_idx, names=species, tree_file=args.tree,
        var_types=var_types, **imputation_options(args),
    )

    # print("fitted: ", fitted, flush=True)
    validation = {}
    if val_idx:
        validation = {"val_idx": val_idx, "X_val": targets, "X_val_fitted": monitor.validation_predictions}
        # The validation predictions are diagnostics. Keep every observed value in both outputs.
        for cols, rows in val_idx.items():
            index = np.ix_(rows, cols)
            fitted[index] = matrix[index]
        if not args.quiet:
            print(f"Returning epoch {monitor.returned_epoch} with validation error "
                  f"{errors[monitor.returned_epoch]:.6g}.")
    completed = completed_columns(columns, fitted, groups, var_types, levels, args.nan_char)
    completed[id_column] = species
    with csv_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(zip(*(completed[name] for name in header)))
    with pickle_path.open("wb") as stream:
        pickle.dump({
            "X_fitted": fitted, "monitor": monitor, "val_errors": errors,
            "species": species, "columns": groups, "var_types": var_types, "levels": levels,
            **validation,
        }, stream, protocol=pickle.HIGHEST_PROTOCOL)
    if not args.quiet:
        print(f"Wrote {csv_path} and {pickle_path} ({monitor.stop_reason})")


def main(argv=None):
    parser = argparse.ArgumentParser(prog="phylok", description=__doc__)
    parser.add_argument("-V", "--version", action="version", version=f"%(prog)s {__version__}")
    commands = parser.add_subparsers(dest="command", required=True)
    training = commands.add_parser("train", help="Train and save a model")
    prediction = commands.add_parser("infer", help="Predict traits from a saved model")
    imputation = commands.add_parser(
        "imputation", help="Fill missing traits in a CSV matrix",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    for command in (training, prediction, imputation):
        command.add_argument("--in", dest="input", type=Path, required=True, help="Input trait CSV")
        output_help = "Completed CSV and matching .pkl file" if command is imputation else "Output file"
        command.add_argument("--out", type=Path, required=True, help=output_help)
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
    imputation.add_argument("--tree", type=Path, required=True, help="Rooted binary Newick tree")
    imputation.add_argument("--types", type=Path, help="Optional column,type CSV. Unlisted traits are continuous")
    imputation.add_argument("--test-fraction", type=float, default=0.2,
                            help="Fraction of observed values per trait held out for validation. Zero disables it")
    imputation.add_argument("--split-weight", type=float_argument(), default=2.0,
                            help="Tree sampling exponent for the validation split")
    add_imputation_arguments(imputation)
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
        {"train": train, "infer": infer, "imputation": impute_csv}[args.command](args)
    except (OSError, EOFError, KeyError, TypeError, ValueError, ImportError, csv.Error,
            pickle.UnpicklingError, np.linalg.LinAlgError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()


"""
phylok imputation --in examples/imputation/traits.csv \
        --tree examples/imputation/taxa.nwk\
        --types examples/imputation/types.csv\
        --out completed.csv\
        --test-fraction 0.2\
        --max-epochs 5\
        --cores 4\
        --sample 100\
        --folds 3
"""
