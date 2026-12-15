# phyloK

Non-parametric phylogenetic regression with tree-biased kernels. phyloK kernelizes the penalized quasi-likelihood and adds the phylogeny to the kernel,

$$k(\mathbf x_i, \mathbf x_j) = \exp\left(-\gamma(\mathbf x_i-\mathbf x_j)^\top\mathbf M(\mathbf x_i-\mathbf x_j)\right) + \exp\left( -\alpha t_{ij} \right) $$

where $t_{ij}$ is the path length between taxa $i$ and $j$, $\alpha$ is learned, and $\mathbf M$ is learned with the average gradient outer product (AGOP). Predictions for new taxa can be corrected using their phylogenetic correlation with the training taxa.

Models:

| Class | Response |
|---|---|
| `phyloK.phyloK_v2.Logistic` | binary |
| `phyloK.phyloK_v2.Multinomial` | multiclass (softmax) |
| `phyloK.phyloK_v2.PhyloKernel` | continuous |

## Installation

```bash
pip install phylok
```

or, from this folder, `pip install .`. Dependencies: `numpy`, `scipy`, `joblib`, and  `phylokrr`. The example below also uses `scikit-learn`.


## Example: the circle function

[`examples/circle_final.py`](examples/circle_final.py) test a binary trait on the 500-taxon tree in `examples/test_tree_v5.txt` and fits the default ("final") phyloK model. The model uses the OU tree-biased kernel, the correction during cross-validation, residual scaling, and diagonal AGOP.

```bash
cd examples
python circle_final.py
```

### Inputs

phyloK takes standardized predictors `X`, responses `y`, and the rescaled path lengths between taxa, `T = 2 D / max(D)`:
- `T_train` is training × training.
- `T_test_train` is test × training.

In the example:
- The two predictors evolve under Brownian motion.
- `y = 1` if $\text{Logistic}(1.35 - \sqrt{\mathbf{x}_1 + 1.5 \mathbf{x}_2^2} + \varepsilon) \geq 0.5$.
- Half of the taxa are held out with a phylogeny-informed split ($\rho = 2$), so the test taxa come from clades with few training relatives.

The correction needs $\mathbf R_{nn}^{-1}\mathbf e$. If the model is given the training tree, this product is computed by recursions on the tree in $O(n)$, instead of a dense $O(n^3)$ solve. The branch lengths must be on the same scale as `T`, so they are divided by the tree height, `max(D) / 2`:

```python
from phyloK.tree_solve import get_training_tree, scale_edges

nodes, _ = parseNewickTree(newick)
# branch lengths on the scale of T
scale_edges(nodes, 2.0 / np.max(D)) 
# row order of X_train
spps_train = np.array(names)[train_idx] 
# pruned to the training taxa: (nodes, root)
tree_train = get_training_tree(nodes, spps_train) 
```

### Fitting

```python
from phyloK.block_cross_validation import k_fold_cv_weigthed
from phyloK.phyloK_v2 import Logistic

model = Logistic(tol=1e-6, max_iter=100, kernel='rbf', verbose=False)
model.memory_qn = len(y_train)

# 100 log-uniform hyperparameter samples, five folds
params = {'lam':   np.logspace(-12, 3, 100, base=2),
          'gamma': np.logspace(-15, 4, 100, base=2)}

W_train = np.full(len(y_train), 1 / len(y_train))
# pruned training tree in each fold
best = k_fold_cv_weigthed(X_train, y_train, T_train, model, W_train, params,
                          folds=5, sample=100, seed=12038, cores=5,
                          nodes=tree_train[0], leaves=spps_train) 

model.set_params(**best)
model.set_training_tree(tree_train, spps_train)   # tree-based solve in the fit and the prediction
model.do_agop, model.agop_diag = True, True   # AGOP after the CV
model.fit(X_train, y_train, T_train)
```

### Prediction

```python
model.do_corr = False
p_uncorrected = model.predict_proba(X_test, T_test_train)
model.do_corr = True
p = model.predict_proba(X_test, T_test_train)   # corrected with the training responses
```

### Output

The cross-validation took about 10 s on 5 cores.

```
500 taxa: 250 training, 250 test (class 1: 0.62 train, 0.54 test)
CV (6 s), best hyperparameters: {'lam': 0.000372, 'gamma': 1.67}
fit (1.0 s): alpha = 3.02
AGOP diagonal: [0.558 1.   ]

Test ROC AUC
  phyloK                 0.898
  phyloK (uncorrected)   0.891
  random forest          0.776
```

Notes:

- During the cross-validation, some hyperparameter samples print `No convergence for weights after 100 iterations`. This is expected for extreme values of `lam` and `gamma`; those samples simply score poorly.
- AGOP is greedy. When no AGOP iteration lowers the objective, the fit without AGOP is kept (`model.M is None`). Here both predictors are relevant, so reweighting them does not help.
- In `predict_proba`, `do_corr` switches the correction of predictions on or off.
- The tree-based solve gives the same predictions as the dense solve (up to about 1e-13 here); it only changes the cost.


## Command line

### Training and inference

```sh
phylok train --in traits.csv --tree taxa.nwk\
  --out model.pkl --regression logistic\
  --types predictor_types.csv

phylok infer --in traits.csv --model model.pkl\
  --out predictions.csv --holdout
```

Training takes one row per taxon with a unique `spps` value matching a tip in a
rooted binary Newick tree. The `y` column contains a number for
`--regression continuous`, one of two labels for `logistic`, or a class label
for `multinomial`. The remaining columns are predictors. For example:

```csv
spps,wing_length,habitat,y
Taxon_A,12.5,forest,carnivore
Taxon_B,9.8,coast,herbivore
Taxon_C,11.2,forest,
Taxon_D,13.1,coast,carnivore
Taxon_E,10.3,forest,herbivore
```

Predictors default to continuous. To declare other types, pass
`--types predictor_types.csv` with a `column,type` header:

```csv
column,type
habitat,categorical
```

`categorical` and `binary` predictors are one-hot encoded. `continuous` and
numeric `ordinal` predictors are standardized with the training means and
standard deviations. Inference uses the saved transformations and encodes any
category unseen in training as all zeros for that predictor. Supply a value
for every predictor.

By default, training holds out rows with a blank `y`. When all responses are
present, it uses the phylogeny-informed split with `--test-fraction 0.5` and
`--split-weight 2`. Use `--split missing` to train on every labeled row.
`--folds`, `--sample`, and `--cores` control cross-validation. Supply both
`--lam` and `--gamma` to skip the search.
The final fit uses five diagonal AGOP iterations by default. Model selection
considers the AGOP fits only. Use `--no-agop` to skip feature reweighting.

New model files use pickle. Only load pickle models from sources you trust.
Inference predicts every row in its CSV by default. `--holdout` restricts
predictions to taxa reserved by training. The input can omit `y`.
The output contains taxon IDs, predictions, class probabilities for
classification, and `y` if supplied. For taxa absent from the saved tree, pass
`--tree` with a Newick tree containing the query and training taxa and
preserving the distances among the training taxa. Use `--no-correction` for
predictions without the latent residual correction.

### Imputing missing traits
```sh
phylok imputation --in examples/imputation/traits.csv \
      --tree examples/imputation/taxa.nwk\
      --types examples/imputation/types.csv\
      --out completed.csv
```

The [example](examples/imputation) has 24 bird species, five traits, and nine
empty cells. It uses AVONET traits (Tobias et al.,
2022) and a pruned BirdTree phylogeny (Jetz et al., 2012).

Supply one row per taxon. The `spps` or `species` column must match tree tips.
Every other column is a trait, including `y` if present. Empty fields indicate
missing values by default. Use `--nan-char 'NaN'` for a file that marks gaps
with the literal text `NaN`.

Omit `--types` to treat all traits as continuous. The optional `column,type`
CSV accepts the same types as training. The example declares `Habitat.Density`
as ordinal and treats `Migration` codes as categories. Unlisted traits remain
continuous.

The default run initializes each gap from the three closest observed taxa
and fits one epoch. Use `--max-epochs 0` for initialization alone, `--k` to
change the neighbor count, or `--use-als` for alternating least squares.
Epoch one uses 10 samples and two folds. Epoch two uses `--sample` and
`--folds`. Later epochs keep candidates within the ranges of each trait's
ten best previous candidates.

To monitor validation error in the terminal, add `--test-fraction 0.2` and
`--max-epochs 3` to the example. The default fraction is zero, which disables
validation. Each trait contributes 20% of its **observed** values, rounded
down. A categorical value is held out as one unit. The split uses the same
tree weighting as training (`--split-weight 2`) and is reproducible with
`--seed`. Existing gaps are never scored.

The held-out values stay hidden from initialization and fitting. The terminal
shows the error after initialization (epoch 0), after each epoch, and for the
epoch returned by the convergence monitor. Lower is better. The score adds
the mean normalized RMSE for numeric traits to the mean total variation
distance for categorical traits. If a numeric holdout has zero variance, the
score uses the remaining observations' standard deviation, or one if those
are constant too. Use `--quiet` to suppress progress messages.

The command writes two files with the same base name.

- `completed.csv` preserves the input rows, columns, and observed values.
  Binary and categorical fills use the original labels. Ordinal fills use
  the closest observed numeric level.
- `completed.pkl` contains the encoded matrix `X_fitted`, convergence
  `monitor`, `val_errors`, and the species and column encodings. With
  validation enabled, it also includes the held-out row indices `val_idx`,
  their true values `X_val`, and the returned epoch's predictions
  `X_val_fitted`. Both the CSV and `X_fitted` retain all observed values.
  Use `--hard-categories` to save class indicators for imputed categories.
