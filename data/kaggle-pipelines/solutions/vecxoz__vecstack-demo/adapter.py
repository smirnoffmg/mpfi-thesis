"""CES adapter: Kaggle kernel vecxoz/vecstack-demo (E70, 06.11.2026).

allstate-claims-severity: the loss of an insurance claim. The kernel's script
re-expressed as a scikit-learn Pipeline; the script itself is not executed. Line
numbers are those of vecstack-demo.py.

  encode — training and test rows together (l. 117–125): every string column coded by
           pd.factorize(sort=True) over all rows; the dense matrix is every column but
           id and loss in the table's order (l. 128–135); the string columns' codes
           one-hot encoded by a OneHotEncoder fitted on all rows (l. 141–145). Fitted on
           every row at once, training part first, as in `run`; the output is the dense
           block and the one-hot block side by side (`n_dense` columns first).
  model  — the author's `stacking` (l. 26–91, his redefinition of vecstack): four
           shuffled folds (fold random_state 0, the function's default), every
           first-level model fitted on three folds and predicting the fourth and the
           whole test, test predictions averaged over the folds (l. 81–83). Level one
           (l. 153–190): on the dense block and log(loss), XGBRegressor (colsample 0.69,
           subsample 0.69, lr 0.1, depth 6, 100 trees), ExtraTreesRegressor (100 trees,
           max_features 0.49, depth 8, min_samples_leaf 2), RandomForestRegressor (100
           trees, max_features 0.22, depth 8, min_samples_leaf 2), predictions exp(·); on
           the one-hot block and log(loss), Ridge(alpha 200) and SGDRegressor(alpha 0.01,
           power_t 0.4), exp(·); on the one-hot block and the raw loss, LinearSVR(C 10).
           Level two (l. 195–199): XGBRegressor (colsample 0.79, subsample 0.59, lr 0.1,
           depth 4, 300 trees) on the six out-of-fold columns and log(loss); the
           submission is exp of its prediction on the six averaged test columns.

The author seeds every model with 0 (XGBoost `seed`, the others `random_state`); here
all of them take the run's model seed, so seed 0 is the author's run. The fold split's
random_state 0 is the author's and stays fixed.

Not carried over: the prints of shapes and of the per-fold MAE (verbose 2), the
submission file.

Today's libraries (20.10/7), as in the E71 check: sklearn.model_selection.KFold for the
removed sklearn.cross_validation.KFold; OneHotEncoder(sparse_output=True); the string
columns are pandas 3 str columns, selected with the object ones. SGDRegressor, LinearSVR
and XGBoost keep today's defaults (max_iter/tol, dual, hist trees).

The codes and the one-hot encoder see training and holdout rows together, as the author
fits them on train and test; a category seen only in the holdout gets its own code and
column, and the sorted codes of the other values shift with it.

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
MAE (the competition's), predictions are losses.
"""

import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge, SGDRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.svm import LinearSVR
from xgboost import XGBRegressor

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "vecxoz/vecstack-demo"
COMPETITION = "allstate-claims-severity"
TASK = "regression"
TARGET = "loss"
METRIC = "mae"
MSS_COLUMNS = ("cat80", "cat79", "cat100")  # 20.10/4
# The models are built inside the stacking wrapper; mpfi moves these by name (PPS).
MODEL_PARAMS = ("n_folds",)
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))


class AuthorEncode(BaseEstimator, TransformerMixin):
    """Lines 117–145 over every row given: dense codes and numbers, then the one-hot block."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorEncode":
        return self

    def transform(self, X: pd.DataFrame) -> sp.csr_matrix:
        z_df = X.copy()
        obj_cols = [c for c in z_df.columns
                    if z_df[c].dtype == object or pd.api.types.is_string_dtype(z_df[c])]
        for col in obj_cols:
            z_df[col] = pd.factorize(z_df[col], sort=True)[0]
        x_cols = [c for c in z_df.columns if c != "id"]
        dense = z_df[x_cols].to_numpy(dtype=float)
        sparse = OneHotEncoder(sparse_output=True).fit_transform(z_df[obj_cols])
        self.n_dense_ = dense.shape[1]
        return sp.hstack([sp.csr_matrix(dense), sparse], format="csr")


def stacking(models: list[Any], X_train: Any, y_train: np.ndarray, X_test: Any,
             transform_target: Any = None, transform_pred: Any = None, n_folds: int = 4,
             shuffle: bool = False, random_state: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Lines 26–91, regression branch; the prints of verbose are left out."""
    kf = KFold(n_folds, shuffle=shuffle, random_state=random_state)
    S_train = np.zeros((X_train.shape[0], len(models)))
    S_test = np.zeros((X_test.shape[0], len(models)))
    for model_counter, model in enumerate(models):
        S_test_temp = np.zeros((X_test.shape[0], kf.get_n_splits()))
        for fold_counter, (tr_index, te_index) in enumerate(kf.split(X_train)):
            X_tr = X_train[tr_index]
            y_tr = y_train[tr_index]
            X_te = X_train[te_index]
            target = y_tr if transform_target is None else transform_target(y_tr)
            model = model.fit(X_tr, target)
            pred_te, pred_test = model.predict(X_te), model.predict(X_test)
            if transform_pred is not None:
                pred_te, pred_test = transform_pred(pred_te), transform_pred(pred_test)
            S_train[te_index, model_counter] = pred_te
            S_test_temp[:, fold_counter] = pred_test
        S_test[:, model_counter] = np.mean(S_test_temp, axis=1)
    return S_train, S_test


class VecStack(RegressorMixin, BaseEstimator):
    """Lines 153–199: three stacking rounds and the second-level XGBoost on their columns."""

    def __init__(self, n_dense: int = 0, n_folds: int = 4, fold_seed: int = 0,
                 random_state: int = 0) -> None:
        self.n_dense = n_dense
        self.n_folds = n_folds
        self.fold_seed = fold_seed
        self.random_state = random_state

    def _blocks(self, X: sp.csr_matrix) -> tuple[np.ndarray, sp.csr_matrix]:
        return X[:, :self.n_dense].toarray(), X[:, self.n_dense:].tocsr()

    def fit(self, X: sp.csr_matrix, y: Any) -> "VecStack":
        self.X_fit_ = X
        self.y_fit_ = np.asarray(y, dtype=float)
        return self

    def predict(self, X: sp.csr_matrix) -> np.ndarray:
        # The author fits level one with the test rows at hand (each fold model predicts
        # them), so the whole stack is built here, on the training rows kept by fit.
        seed = self.random_state
        dense_train, sparse_train = self._blocks(self.X_fit_)
        dense_test, sparse_test = self._blocks(X)
        y_train = self.y_fit_
        folds = {"n_folds": self.n_folds, "shuffle": True, "random_state": self.fold_seed}
        models_1 = [
            XGBRegressor(random_state=seed, n_jobs=N_JOBS, colsample_bytree=0.69, subsample=0.69,
                         learning_rate=0.1, max_depth=6, min_child_weight=1, n_estimators=100),
            ExtraTreesRegressor(random_state=seed, n_jobs=N_JOBS, n_estimators=100,
                                max_features=0.49, max_depth=8, min_samples_leaf=2),
            RandomForestRegressor(random_state=seed, n_jobs=N_JOBS, n_estimators=100,
                                  max_features=0.22, max_depth=8, min_samples_leaf=2),
        ]
        S_train_1, S_test_1 = stacking(models_1, dense_train, y_train, dense_test,
                                       transform_target=np.log, transform_pred=np.exp, **folds)
        models_2 = [Ridge(alpha=200), SGDRegressor(random_state=seed, alpha=0.01, power_t=0.40)]
        S_train_2, S_test_2 = stacking(models_2, sparse_train, y_train, sparse_test,
                                       transform_target=np.log, transform_pred=np.exp, **folds)
        models_3 = [LinearSVR(random_state=seed, C=10)]
        S_train_3, S_test_3 = stacking(models_3, sparse_train, y_train, sparse_test, **folds)
        model = XGBRegressor(random_state=seed, n_jobs=N_JOBS, colsample_bytree=0.79,
                             subsample=0.59, learning_rate=0.1, max_depth=4, min_child_weight=1,
                             n_estimators=300)
        model = model.fit(np.c_[S_train_1, S_train_2, S_train_3], np.log(y_train))
        return np.exp(model.predict(np.c_[S_test_1, S_test_2, S_test_3]))


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    return Pipeline([("encode", AuthorEncode()), ("model", VecStack())])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    train, held = frame.loc[~test], frame.loc[test]
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    prepare, model = pipeline[:-1], pipeline.steps[-1][1]
    features = prepare.fit_transform(pd.concat([train, held]).drop(columns=[TARGET]))
    model.set_params(n_dense=prepare.steps[-1][1].n_dense_)
    model.fit(features[:len(train)], train[TARGET].to_numpy())
    predicted = model.predict(features[len(train):])
    metric = float(mean_absolute_error(held[TARGET], predicted))
    return RunResult(metric, held.index.to_numpy(), predicted)
