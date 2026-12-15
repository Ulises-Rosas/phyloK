"""Command-line options shared by CSV and simulation-batch imputation."""

import argparse
import math

from phyloK.imputation import DEFAULT_SEED, MODEL_MODULE


def int_argument(minimum, maximum=None):
    def parse(value):
        number = int(value)
        if number < minimum or (maximum is not None and number > maximum):
            bounds = f"at least {minimum}" if maximum is None else f"between {minimum} and {maximum}"
            raise argparse.ArgumentTypeError(f"expected an integer {bounds}")
        return number
    return parse


def float_argument(allow_zero=False):
    def parse(value):
        number = float(value)
        if not math.isfinite(number) or number < 0 or (number == 0 and not allow_zero):
            sign = "nonnegative" if allow_zero else "positive"
            raise argparse.ArgumentTypeError(f"expected a finite {sign} number")
        return number
    return parse


def add_imputation_arguments(parser):
    positive_int, nonnegative_int = int_argument(1), int_argument(0)
    positive_float, nonnegative_float = float_argument(), float_argument(allow_zero=True)
    parser.add_argument("--nan-char", default="", help="Missing value marker (default: empty field)")
    parser.add_argument("--k", type=positive_int, default=3,
                        help="Number of nearest taxa used to initialize each missing trait")
    parser.add_argument("--use-als", action="store_true",
                        help="Initialize missing entries with alternating least squares")
    parser.add_argument("--lambda-r", type=positive_float, default=4, help="Shared ALS penalty")
    parser.add_argument("--lambda1", type=positive_float, help="Override the first ALS penalty")
    parser.add_argument("--lambda2", type=positive_float, help="Override the second ALS penalty")
    parser.add_argument("--als-epochs", type=positive_int, default=4, help="Maximum ALS epochs")
    parser.add_argument("--als-tol", type=positive_float, default=0.001, help="ALS convergence threshold")
    parser.add_argument("--als-rank", type=positive_int, help="Override the ALS rank (integer square root of trait count)")
    parser.add_argument("--max-epochs", type=nonnegative_int, default=5,
                        help="Maximum chained passes. Zero returns initialization")
    parser.add_argument("--tol-cont", type=nonnegative_float, default=1e-3, help="Continuous convergence tolerance")
    parser.add_argument("--tol-cat", type=nonnegative_float, default=5e-3, help="Categorical convergence tolerance")
    parser.add_argument("--eps", type=positive_float, default=1e-12, help="Variance floor for error reporting")
    parser.add_argument("--patience", type=nonnegative_int, default=1, help="Number of consecutive worse passes to allow")
    parser.add_argument("--folds", type=int_argument(2), default=3,
                        help="Cross-validation folds. Each fold needs at least two tips")
    parser.add_argument("--sample", type=positive_int, default=100,
                        help="Cross-validation samples in epoch two. Epoch one uses 10, and later epochs prune the previous candidates")
    parser.add_argument("--cores", type=positive_int, default=5, help="Cross-validation worker processes")
    parser.add_argument("--seed", type=int_argument(0, 2**32 - 1), default=DEFAULT_SEED,
                        help="Cross-validation and ALS seed")
    parser.add_argument("--model-module", default=MODEL_MODULE, help="Module providing the phyloK model classes")
    parser.add_argument("--model-max-iter", type=positive_int, default=100, help="Maximum iterations within a model fit")
    parser.add_argument("--cv-tol", type=positive_float, default=1e-3, help="Model tolerance during cross-validation")
    parser.add_argument("--fit-tol", type=positive_float, default=1e-6, help="Model tolerance during final fit")
    parser.add_argument("--hard-categories", action="store_true", help="Write binary and one-hot class predictions")
    parser.add_argument("--quiet", action="store_true", help="Suppress progress and validation messages")


def imputation_options(args):
    """Map shared command options to the imputation API."""
    return dict(
        use_ALS=args.use_als, k=args.k, max_epochs=args.max_epochs,
        lambda1=args.lambda_r if args.lambda1 is None else args.lambda1,
        lambda2=args.lambda_r if args.lambda2 is None else args.lambda2,
        folds=args.folds, sample=args.sample, cores=args.cores, seed=args.seed,
        tol_cont=args.tol_cont, tol_cat=args.tol_cat, patience=args.patience,
        eps=args.eps, als_epochs=args.als_epochs, als_tol=args.als_tol,
        als_rank=args.als_rank, model_module=args.model_module,
        model_max_iter=args.model_max_iter, cv_tol=args.cv_tol, fit_tol=args.fit_tol,
        verbose= not args.quiet, hard_categories=args.hard_categories,
    )
