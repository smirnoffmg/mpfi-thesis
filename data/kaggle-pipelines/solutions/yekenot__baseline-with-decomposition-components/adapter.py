"""CES adapter: Kaggle kernel yekenot/baseline-with-decomposition-components (E70, 06.11.2026).

santander-value-prediction-challenge: the value of a customer's transactions, scored by
RMSLE. The author's script re-expressed as a scikit-learn Pipeline; the script is not
executed. Line numbers are those of baseline-with-decomposition-components.py.

  zeros    — every column after ID and target (lines 19–21) whose count of zero values
             reaches 98 % of the training rows (PERC_TRESHOLD, line 14) is dropped, as are
             ID and target (lines 23–32). The count is the author's: the value_counts entry
             of 0, taken as the first element of a list, so a column with no zero at all
             raises IndexError, as the author's line 20 does.
  decompose — PCA, TruncatedSVD, FastICA, FactorAnalysis, GaussianRandomProjection
             (eps 0.1) and SparseRandomProjection (dense output), 22 components each
             (N_COMP, line 15), fitted on the training rows and applied to the others
             (lines 36–70); their columns appended in the author's interleaved order
             pca_i, tsvd_i, ica_i, fa_i, grp_i, srp_i for i = 1..22 (lines 72–85).
  model    — CatBoostRegressor on log1p(target) (line 18): 1000 iterations, lr 0.1,
             depth 4, l2_leaf_reg 20, Bernoulli bootstrap with subsample 0.6, RMSE, early
             stopping after 45 iterations without improvement on the held-out fold, best
             model kept (lines 102–119), one per fold of KFold(5, shuffle, random_state
             546789) over the training rows (line 94); the test prediction is the mean of
             the five folds' log predictions (line 122), returned as exp(mean) − 1
             (line 127).

Seeds: the author seeds every decomposition and CatBoost with 17; here they all take the
run's seed (seed 17 is the author's run). The fold seed 546789 stays fixed.
Behaviour on today's libraries (20.10/7), the same as the E71 check gives the original:
FastICA whitens to unit variance (scikit-learn 1.3 changed the default from the author's
arbitrary variance); `.ix` (line 99) is `.loc`, which on the training frame's RangeIndex
is the same rows.

Not transferred: printed shapes and the out-of-fold RMSLE (lines 89–92, 121, 124–126),
which do not feed the submission; the submission file (line 128).

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric RMSLE
on the raw target; predictions are the submitted values.
"""

import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin
from sklearn.decomposition import PCA, FactorAnalysis, FastICA, TruncatedSVD
from sklearn.metrics import mean_squared_log_error
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline
from sklearn.random_projection import GaussianRandomProjection, SparseRandomProjection

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "yekenot/baseline-with-decomposition-components"
COMPETITION = "santander-value-prediction-challenge"
TASK = "regression"
TARGET = "target"
METRIC = "rmsle"
MSS_COLUMNS = ("f190486d6", "024c577b9", "5c6487af1")  # 20.10/4
# The CatBoost settings live inside the fold loop; mpfi moves them by name (PPS).
MODEL_PARAMS = ("depth", "l2_leaf_reg")
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))
PERC_TRESHOLD = 0.98
N_COMP = 22
EXCLUDE = ("ID", TARGET)


def _zero_count(column: pd.Series) -> int:
    return [i[1] for i in list(column.value_counts().items()) if i[0] == 0][0]


class DropMostlyZero(BaseEstimator, TransformerMixin):
    """Lines 19–32: drop the columns that are zero in at least 98 % of training rows."""

    def __init__(self, perc_treshold: float = PERC_TRESHOLD) -> None:
        self.perc_treshold = perc_treshold

    def fit(self, X: pd.DataFrame, y: Any = None) -> "DropMostlyZero":
        # The author's frame starts with ID and target; X lacks the target, so skip ID only.
        drop = {c for c in X.columns[1:] if _zero_count(X[c]) >= X.shape[0] * self.perc_treshold}
        self.features_ = [c for c in X.columns if c not in drop and c not in EXCLUDE]
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return X[self.features_]


class Decompositions(BaseEstimator, TransformerMixin):
    """Lines 36–85: six decompositions of 22 components appended to the features."""

    def __init__(self, n_comp: int = N_COMP, random_state: int = 0) -> None:
        self.n_comp = n_comp
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y: Any = None) -> "Decompositions":
        self.fit_transform(X)
        return self

    def _makers(self) -> list[tuple[str, Any]]:
        n, seed = self.n_comp, self.random_state
        return [
            ("pca", PCA(n_components=n, random_state=seed)),
            ("tsvd", TruncatedSVD(n_components=n, random_state=seed)),
            ("ica", FastICA(n_components=n, random_state=seed)),
            ("fa", FactorAnalysis(n_components=n, random_state=seed)),
            ("grp", GaussianRandomProjection(n_components=n, eps=0.1, random_state=seed)),
            ("srp", SparseRandomProjection(n_components=n, dense_output=True, random_state=seed)),
        ]

    def _append(self, X: pd.DataFrame, results: dict[str, np.ndarray]) -> pd.DataFrame:
        out = X.copy()
        for i in range(1, self.n_comp + 1):
            for prefix, _ in self.models_:
                out[prefix + '_' + str(i)] = results[prefix][:, i - 1]
        return out

    def fit_transform(self, X: pd.DataFrame, y: Any = None, **fit_params: Any) -> pd.DataFrame:
        self.models_ = self._makers()
        results = {prefix: model.fit_transform(X) for prefix, model in self.models_}
        return self._append(X, results)

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        results = {prefix: model.transform(X) for prefix, model in self.models_}
        return self._append(X, results)


class FoldCatBoost(RegressorMixin, BaseEstimator):
    """Lines 94–122: five CatBoost models on log1p(target), one per fold, averaged."""

    def __init__(self, depth: int = 4, l2_leaf_reg: float = 20, random_state: int = 0) -> None:
        self.depth = depth
        self.l2_leaf_reg = l2_leaf_reg
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y: Any) -> "FoldCatBoost":
        target = np.log1p(np.asarray(y))
        X = X.reset_index(drop=True)
        folds = KFold(n_splits=5, shuffle=True, random_state=546789)
        self.models_ = []
        for trn_idx, val_idx in folds.split(X):
            model = CatBoostRegressor(iterations=1000, learning_rate=0.1, depth=self.depth,
                                      l2_leaf_reg=self.l2_leaf_reg, bootstrap_type='Bernoulli',
                                      subsample=0.6, eval_metric='RMSE', metric_period=50,
                                      od_type='Iter', od_wait=45, random_seed=self.random_state,
                                      allow_writing_files=False, thread_count=N_JOBS)
            model.fit(X.loc[trn_idx], target[trn_idx], eval_set=(X.loc[val_idx], target[val_idx]),
                      cat_features=[], use_best_model=True, verbose=False)
            self.models_.append(model)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        sub_preds = np.zeros(X.shape[0])
        for model in self.models_:
            sub_preds += model.predict(X) / len(self.models_)
        return np.exp(sub_preds) - 1


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    return Pipeline([("zeros", DropMostlyZero()), ("decompose", Decompositions()),
                     ("model", FoldCatBoost())])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    features = frame.drop(columns=[TARGET])
    pipeline.fit(features.loc[~test], frame.loc[~test, TARGET])
    predicted = pipeline.predict(features.loc[test])
    truth = frame.loc[test, TARGET].to_numpy()
    metric = np.sqrt(mean_squared_log_error(truth, np.clip(predicted, 0, None)))
    return RunResult(float(metric), frame.index[test].to_numpy(), predicted)
