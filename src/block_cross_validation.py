import os
import time
from collections import deque

# joblib (loky backend) instead of multiprocessing:
#  - each worker limits its BLAS threads (about cores / n_jobs), which avoids
#    oversubscription (n_jobs processes x all-core BLAS threads)
from joblib import Parallel, delayed

import numpy as np

from phyloK.alpha_beta_weighting import weighted_sample
from phyloK.utils import progressbar


def sample_hyperParams(params, seed, sample, verbose):
    """
    Random search for hyperparameter tuning using k-fold cross-validation

    Parameters
    ----------
    params : dict
        hyperparameters to sample from

    seed : int
        random seed

    sample : int
        number of samples

    verbose : bool
        print number of unique hyperparameters

    Returns
    -------
    np.ndarray
        sampled hyperparameters

    dict
        index of hyperparameters

    list
        names of hyperparameters
    """

    np.random.seed(seed=seed)
    # make random choice from the grid of hyperparameters
    P_n = params.keys()
    P_r = np.zeros((sample, len(P_n))) # random hyperparameters

    P_index = {}
    for n,k in enumerate(P_n):
        P_r[:,n] = np.random.choice(params[k], sample, )
        P_index[k] = n

    if verbose:
        # check tested_params are unique
        P_r = np.unique(P_r, axis=0)
        print("Number of unique hyperparameters: ", P_r.shape[0])

    return  P_r, P_index, P_n

def pick_init_index(P_index, P_r, seed):
    """
    Pick the initial index for the hyperparameters
    """

    np.random.seed(seed=seed)
    # get the lambda index
    lam_idx = ""
    if "lambda" in P_index:
        lam_idx = P_index["lambda"]

    if "lam" in P_index:
        lam_idx = P_index["lam"]

    if lam_idx:
        init_idx = np.argmax(P_r[:,lam_idx])
        # ave = np.mean(P_r[:,lam_idx])
        # init_idx = np.argmin(np.abs(P_r[:,lam_idx] - ave))
    else:
        init_idx = np.random.randint(P_r.shape[0])
        
    return init_idx

def init_model(X_train, y_train, vcv_train, model, 
                    param_init, verbose = False):
    """
    Initialize the model.
    This initialization of the model is used at the beginning of every
    fold. This set the inverse of the inverse of the correlation matrix
    and the initial alpha.
    
    if it is the first fold iteration, the alpha is calculated
    from the initial hyperparameters. Otherwise, the previous
    solution is used as the initial alpha.

    For a given fold, the correlation matrix is the same
    for all the hyperparameters, then inverse of the correlation
    matrix is calculated only once at the beginning of the fold.
    """
    # for the initial model, R inv should be calculated
    model.copy_R_inv = False


    # for the initial model, initial params should be random
    # when it is the first fold iteration. Otherwise
    # we can use the previous solution as the initial
    # i is the fold index
    # model.warm_start = False if i == 0 else True
    model.warm_start = False

    # set the initial hyperparameters
    model.set_params(**param_init)
    # model fit, while also setting the R_inv matrix
    time_start = time.time()
    model.fit(X_train, y_train, vcv_train)
    time_end = time.time()
    if verbose:
        print(f"Initial model fit time: {time_end - time_start:.2f} seconds")

    # for the next iteration weight is used (if not parallel)
    model.warm_start = False

    # for the next iteration R_inv is used
    model.copy_R_inv = True 


def sort_P_r(P_r, P_index):

    if "lambda" in P_index: 
        lam_index = P_index["lambda"]

    elif "lam" in P_index:
        lam_index = P_index["lam"]

    else:
        lam_index = None

    if lam_index is not None:
        P_r = P_r[np.argsort(P_r[:,lam_index], )[::-1],]

    return P_r

def error_fn(model, 
             X_train, y_train, vcv_train,
             X_test, y_test, vcv_test_12,
             metric, tmp_param, verbose,
             i,j):

    is_vcv =  isinstance(vcv_train, np.ndarray)

    model.set_params(**tmp_param)
    # vcv copied
    # from init_model
    model.fit(X_train, y_train, vcv_train)

    if model.process != 'none' and is_vcv:
        tmp_err = model.score(X_test, y_test, vcv_test_12, metric =metric)*len(y_test)

    else:
        tmp_err = model.score(X_test, y_test, None, metric = metric)*len(y_test)

    if verbose:
        print(f" fold: {i}, hyperparam {j}: {tmp_param}, u: {model.psc}, alpha: {np.exp(-model.psc)}, error: {tmp_err}")

    return [j, tmp_err]


def k_fold_cv_weigthed(X, y, vcv, model, W,
                       params,
                       folds = 3, 
                       sample = 100,
                       verbose = True,
                       seed = 12038,
                       metric = 'log_loss',
                       cores = 5,
                       nodes = None,
                       leaves = None,
                       *,
                       candidates=None,
                       return_scores=False):
    """
    Perform k-fold cross-validation with weighted sampling of training data.

    Pass candidates to evaluate a fixed matrix of parameter combinations, with
    columns in params order. With return_scores, return the best parameters,
    the evaluated matrix, and the mean validation error across folds for each
    row. The best parameters still use the fold-size-weighted score.
    """
    
    model.verbose = False
    np.random.seed(seed=seed)
    rng = np.random.RandomState(seed=seed)
    
    # X = X_train
    if candidates is None:
        P_r, P_index, P_n = sample_hyperParams(params, seed, sample, verbose)
    else:
        P_n = list(params)
        P_index = {name: i for i, name in enumerate(P_n)}
        P_r = np.asarray(candidates)
        if P_r.ndim != 2 or not len(P_r) or P_r.shape[1] != len(P_n):
            raise ValueError("Expected a nonempty candidate matrix with one column per parameter")
    
    # if lambda is present, then sort by lambda
    P_r = sort_P_r(P_r, P_index)

    # a random index if lambda is not present. 
    # otherwise (most typical), the index with the highest lambda
    init_idx = pick_init_index(P_index, P_r, seed)
    param_init = dict(zip(P_n, P_r[init_idx,:]))

    n = y.shape[0]
    # linked list to store all the errors
    all_errors = deque([])
    myfolds = weighted_sample(W, rng, folds=folds)
    if return_scores:
        fold_error_sum = np.zeros(len(P_r))

    # O(n^3*folds*sample)
    for i, (train_idx, test_idx) in enumerate(myfolds):
        if verbose:
            print("Fold: ", i)
        # print(test_idx)
        X_train, X_test = X[train_idx, :], X[test_idx, :]
        y_train, y_test = y[train_idx], y[test_idx]

        is_vcv =  isinstance(vcv, np.ndarray)
        vcv_train = None
        vcv_test_12 = None

        if is_vcv:
            vcv_train   = vcv[np.ix_(train_idx,train_idx)]
            vcv_test_12 = vcv[np.ix_(test_idx ,train_idx)]
            if nodes is not None and leaves is not None:
                model.set_training_tree(nodes, leaves[train_idx])

        elif not is_vcv and model.process != 'none':
            raise ValueError("Missing correlation structure at Cross validation")
        
        else:
            # everything is None
            pass

        # inverse of the correlation is calculated only once
        # This is used to test all the rest of hyperparameters
        # An initial alpha is calculated from a previously 
        # specified hyperparameter. This initial alpha is
        # used for all the folds
        init_model(X_train, y_train, vcv_train,
                   model, param_init, verbose = verbose)
        
        # init_err1 = model.score(X_test, y_test, vcv_test_12)*len(y_test)
        # init_err2 = model.score(X_test, y_test, None)*len(y_test)
        # init_err = max(init_err1, init_err2)

        if model.process != 'none' and is_vcv:
            init_err = model.score(X_test, y_test, vcv_test_12, metric = metric)*len(y_test)

        else:
            init_err = model.score(X_test, y_test, None, metric =metric)*len(y_test)

        all_errors.append([init_idx, init_err])

        # preout = []
        # for j, p_j in enumerate(P_r):
        #     if j == init_idx:
        #         continue

        #     tmp_param = dict(zip(P_n, p_j))
        #     jerr = error_fn(model, 
        #             X_train, y_train, vcv_train,
        #             X_test, y_test, vcv_test_12,
        #             metric, tmp_param, verbose, i, j)
        #     preout.append(jerr)

        # for errors in preout:
        #     all_errors.append(errors)

        # one task per hyperparameter sample (results come back in order)
        preout = Parallel(n_jobs = cores)(
            delayed(error_fn)(model,
                              X_train, y_train, vcv_train,
                              X_test, y_test, vcv_test_12,
                              metric, dict(zip(P_n, p_j)), verbose, i, j)
            for j, p_j in enumerate(P_r) if j != init_idx
        )
        all_errors.extend(preout)
        if return_scores:
            fold_error_sum[init_idx] += init_err / len(y_test)
            for candidate_idx, error in preout:
                fold_error_sum[candidate_idx] += error / len(y_test)

    # O(sample*folds)
    out = {}
    for pi, err in all_errors:
        if pi in out:
            out[pi] += (err/n)
        else:    
            out[pi] = (err/n)
    
    # out = lkrgee_best_params # for testing
    # print("Time taken: ", time.time() - start)
    
    # O(sample * log sample)
    # a failed fit can give a nan error: never choose it (nan breaks sorting)
    best_pi,best_err = sorted(out.items(),
                              key=lambda kv: np.inf if np.isnan(kv[1]) else kv[1])[0]
    best_ = dict(zip(P_n, P_r[best_pi,:]))

    if verbose:
        print("CV score: ", best_err)

    # This let model fit with another correlation matrix
    model.copy_R_inv = False
    # let the model start with new alpha
    model.warm_start = False
    if return_scores:
        return best_, P_r, fold_error_sum / len(myfolds)
    return best_
