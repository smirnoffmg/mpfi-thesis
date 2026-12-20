"""CES adapter: Kaggle kernel alexxanderlarko/xgboost-al0708 (E70, 01.11.2026).

liberty-mutual-group-property-inspection-prediction: the hazard score of a property,
scored by normalized Gini. The script's model re-expressed as a scikit-learn Pipeline;
the script is not executed. Line numbers are those of xgboost-al0708.py.

  features — Hazard taken off (lines 72–73), T2_V10, T2_V7, T1_V13 and T1_V10 dropped
             (lines 79–87), then two views of the same rows (lines 93–114):
             a dense float matrix with every column label encoded over training and
             test rows together (lines 93–104), and the sparse one-hot matrix of a
             DictVectorizer fitted on those rows (strings one-hot, numbers as they are;
             lines 110–114). Like the author's train/test concatenation, both are
             fitted on every row at once: the training part first, the holdout after
             (`first_part` rows). The Id column is the author's index (line 68).
  model    — the author's xgboost_pred (lines 19–65) on each view (lines 107, 117): reg:linear, eta
             0.005, min_child_weight 6, subsample 0.7, colsample_bytree 0.7,
             max_depth 9, up to 10000 rounds stopping after 120 on the first 4000 rows
             of the training rows (in their order); then the same on the rows reversed
             with log(Hazard), validated on the last 4000; the two boosters predict up to
             best_iteration (ntree_limit=best_iteration) and are blended 1.4 / 8.6. The
             views are blended as 0.47·p1^0.05 + 0.53·p2^0.05 (line 120).

Not carried over: random.seed(9001) (line 88; the Python generator is used by nothing),
the submission file (lines 123–125).

The author sets no xgboost seed (0 by default); here the run's model seed, as `seed` of
all four boosters. Today's libraries (20.10/7): reg:linear is still an alias of
reg:squarederror in xgboost 3.4.1, silent is ignored with a warning, ntree_limit is
iteration_range=(0, best_iteration), trees are hist (the default of xgboost 3.4.1).

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
normalized Gini (the competition's), predictions are the blended scores.
"""

import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import scipy.sparse as sp
import xgboost as xgb
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin
from sklearn.feature_extraction import DictVectorizer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "alexxanderlarko/xgboost-al0708"
COMPETITION = "liberty-mutual-group-property-inspection-prediction"
TASK = "regression"
TARGET = "Hazard"
METRIC = "normalized_gini"
MSS_COLUMNS = ("T1_V2", "T1_V1", "T1_V11")  # 20.10/4
# The booster settings live inside the wrapper; mpfi moves them by name (PPS).
MODEL_PARAMS = ("max_depth", "min_child_weight")
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))
DROPPED = ["T2_V10", "T2_V7", "T1_V13", "T1_V10"]
OFFSET = 4000
NUM_ROUNDS = 10000
STOPPING = 120


class AuthorViews(BaseEstimator, TransformerMixin):
    """Lines 72–114 over every row given: (label-encoded dense, DictVectorizer sparse)."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorViews":
        return self

    def transform(self, X: pd.DataFrame) -> tuple[np.ndarray, sp.csr_matrix]:
        df = X.drop(columns=["Id", *DROPPED])
        dense = np.array(df)
        for i in range(dense.shape[1]):
            dense[:, i] = LabelEncoder().fit_transform(list(dense[:, i]))
        records = df.to_dict("records")
        return dense.astype(float), DictVectorizer().fit_transform(records)


def _xgboost_pred(params: list[tuple[str, Any]], train: Any, labels: np.ndarray, test: Any) -> np.ndarray:
    xgtest = xgb.DMatrix(test)
    preds = []
    for rows, y in ((train, labels), (train[::-1, :], np.log(labels[::-1]))):
        xgtrain = xgb.DMatrix(rows[OFFSET:, :], label=y[OFFSET:])
        xgval = xgb.DMatrix(rows[:OFFSET, :], label=y[:OFFSET])
        model = xgb.train(params, xgtrain, NUM_ROUNDS, [(xgtrain, "train"), (xgval, "val")],
                          early_stopping_rounds=STOPPING, verbose_eval=False)
        preds.append(model.predict(xgtest, iteration_range=(0, model.best_iteration)))
    return preds[0] * 1.4 + preds[1] * 8.6


class TwoViewBlend(RegressorMixin, BaseEstimator):
    """Lines 19–65 and 107–120: xgboost_pred on each view, blended by powers 0.05."""

    def __init__(self, random_state: int = 0, max_depth: int = 9, min_child_weight: int = 6) -> None:
        self.random_state = random_state
        self.max_depth = max_depth
        self.min_child_weight = min_child_weight

    def fit(self, X: tuple[np.ndarray, Any], y: Any) -> "TwoViewBlend":
        self.train_ = X
        self.labels_ = np.asarray(y, dtype=float)
        return self

    def _params(self) -> list[tuple[str, Any]]:
        return [("objective", "reg:linear"), ("eta", 0.005), ("min_child_weight", self.min_child_weight),
                ("subsample", 0.7), ("colsample_bytree", 0.7), ("scale_pos_weight", 1),
                ("max_depth", self.max_depth), ("seed", self.random_state), ("nthread", N_JOBS)]

    def predict(self, X: tuple[np.ndarray, Any]) -> np.ndarray:
        # The author trains inside the prediction function; training here keeps that shape.
        p1 = _xgboost_pred(self._params(), self.train_[0], self.labels_, X[0])
        p2 = _xgboost_pred(self._params(), self.train_[1], self.labels_, X[1])
        return 0.47 * (p1 ** 0.05) + 0.53 * (p2 ** 0.05)


def _gini(y: np.ndarray, p: np.ndarray) -> float:
    rows = np.asarray(np.c_[y, p, np.arange(len(y))], dtype=float)
    rows = rows[np.lexsort((rows[:, 2], -rows[:, 1]))]
    return float((rows[:, 0].cumsum().sum() / rows[:, 0].sum() - (len(y) + 1) / 2) / len(y))


def normalized_gini(y: np.ndarray, p: np.ndarray) -> float:
    return _gini(y, p) / _gini(y, y)


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    return Pipeline([("features", AuthorViews()), ("model", TwoViewBlend())])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    train, held = frame.loc[~test], frame.loc[test]
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    prepare, model = pipeline[:-1], pipeline.steps[-1][1]
    dense, sparse = prepare.fit_transform(pd.concat([train, held]).drop(columns=[TARGET]))
    n = len(train)
    model.fit((dense[:n], sparse[:n, :]), train[TARGET].to_numpy())
    predicted = model.predict((dense[n:], sparse[n:, :]))
    metric = normalized_gini(held[TARGET].to_numpy(), predicted)
    return RunResult(metric, held.index.to_numpy(), predicted)
