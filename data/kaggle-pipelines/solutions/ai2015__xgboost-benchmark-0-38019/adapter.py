"""CES adapter: Kaggle kernel ai2015/xgboost-benchmark-0-38019 (E70, 05.11.2026).

liberty-mutual-group-property-inspection-prediction: the hazard score of a property,
scored by normalized Gini. The author's script re-expressed as a scikit-learn Pipeline;
the script is not executed. Line numbers are those of xgboost-benchmark-0-38019.py.

  encode — the Id column is the index and leaves the features (line 35, index_col=0);
           every column whose value in the training part's second row (position 1) is a
           string is label encoded by a LabelEncoder fitted on the training part and the
           holdout together (lines 49–54); then the whole matrix becomes float (61–62).
           As in the author's train/test lists, it is fitted on every row at once: the
           training part first, the holdout after.
  model  — two xgboost boosters (lines 64–105): rank:pairwise, eta 0.01,
           min_child_weight 5, subsample 0.8, scale_pos_weight 1, silent 1, max_depth 70,
           up to 2000 rounds, early stopping after 5 rounds on the last watchlist set.
           The first trains on training rows from position 5000 on and stops on the
           first 5000 (lines 76–87); the second does the same on the training part in
           reverse row order (lines 96–103).
  output — each booster's holdout scores go through np.argsort, and the two argsort
           vectors are added (lines 89, 105, 112). This is the author's submission as
           written: argsort gives, for position j, the index of the j-th smallest score,
           not the rank of row j (the rank code is commented out at lines 90–92 and
           107–108), so the value of a holdout row is not its own score's rank. Kept as
           written (05.11 r); see check.json.

Not transferred: the "gini score on training set" prints (lines 88, 104; they feed
nothing into the submission), the submission file (lines 115–117).

Behaviour on today's libraries (20.10/7), the same as the E71 check gives the original:
xgboost 3 stops on ndcg@32 by default for rank:pairwise and refuses Hazard above 31
under the exponential gain, so ndcg_exp_gain is switched off as the error asks; pairs
are built by today's default (topk); "silent" and "scale_pos_weight" are ignored by
xgboost 3 with a warning; the boosters keep every round they trained.

Seeds: the author sets no seed; xgboost's default seed 0 is replaced by the run seed.
Threads: nthread is CES_N_JOBS (the original's patches set nthread 4).

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`, regression,
not stratified); metric normalized Gini of the submitted values against Hazard.
"""

import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn import preprocessing
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin
from sklearn.pipeline import Pipeline

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "ai2015/xgboost-benchmark-0-38019"
COMPETITION = "liberty-mutual-group-property-inspection-prediction"
TASK = "regression"
TARGET = "Hazard"
METRIC = "normalized_gini"
MSS_COLUMNS = ("T1_V2", "T1_V1", "T1_V11")  # 20.10/4
# The booster settings live inside the wrapper; mpfi moves them by name (PPS).
MODEL_PARAMS = ("max_depth", "min_child_weight")
SPLIT_SEED = kaggle.SPLIT_SEED
KEY = "Id"

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))


def _gini(y: np.ndarray, p: np.ndarray) -> float:
    rows = np.asarray(np.c_[y, p, np.arange(len(y))], dtype=float)
    rows = rows[np.lexsort((rows[:, 2], -rows[:, 1]))]
    return float((rows[:, 0].cumsum().sum() / rows[:, 0].sum() - (len(y) + 1) / 2) / len(y))


def normalized_gini(y: Any, p: Any) -> float:
    y, p = np.asarray(y, dtype=float), np.asarray(p, dtype=float)
    return _gini(y, p) / _gini(y, y)


class LabelEncodeTogether(BaseEstimator, TransformerMixin):
    """Lines 45–62 over every row given, the training part first (row 1 decides the type)."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "LabelEncodeTogether":
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        matrix = np.array(X.drop(columns=[KEY], errors="ignore"))
        for i in range(matrix.shape[1]):
            if type(matrix[1, i]) is str:
                lbl = preprocessing.LabelEncoder()
                lbl.fit(list(matrix[:, i]))
                matrix[:, i] = lbl.transform(matrix[:, i])
        return matrix.astype(float)


class TwoWayRankBoost(RegressorMixin, BaseEstimator):
    """Lines 64–112: two early-stopped rank:pairwise boosters, their argsorts added."""

    def __init__(self, eta: float = 0.01, min_child_weight: float = 5, subsample: float = 0.8,
                 max_depth: int = 70, num_rounds: int = 2000, offset: int = 5000,
                 early_stopping_rounds: int = 5, random_state: int = 0) -> None:
        self.eta = eta
        self.min_child_weight = min_child_weight
        self.subsample = subsample
        self.max_depth = max_depth
        self.num_rounds = num_rounds
        self.offset = offset
        self.early_stopping_rounds = early_stopping_rounds
        self.random_state = random_state

    def _params(self) -> list[tuple[str, Any]]:
        params: dict[str, Any] = {}
        params["objective"] = "rank:pairwise"
        params["eta"] = self.eta
        params["min_child_weight"] = self.min_child_weight
        params["subsample"] = self.subsample
        params["scale_pos_weight"] = 1.0
        params["silent"] = 1
        params["max_depth"] = self.max_depth
        params["seed"] = self.random_state
        params["nthread"] = N_JOBS
        # xgboost 2+ stops on ndcg by default, which refuses Hazard above 31 with the
        # exponential gain; the error asks for this switch (20.10/7, as in the original).
        params["ndcg_exp_gain"] = False
        return list(params.items())

    def _train(self, train: np.ndarray, labels: np.ndarray) -> xgb.Booster:
        offset = self.offset
        xgtrain = xgb.DMatrix(train[offset:, :], label=labels[offset:])
        xgval = xgb.DMatrix(train[:offset, :], label=labels[:offset])
        watchlist = [(xgtrain, 'train'), (xgval, 'val')]
        return xgb.train(self._params(), xgtrain, self.num_rounds, watchlist,
                         early_stopping_rounds=self.early_stopping_rounds, verbose_eval=False)

    def fit(self, X: np.ndarray, y: Any) -> "TwoWayRankBoost":
        train, labels = np.asarray(X), np.asarray(y)
        self.boosters_ = [self._train(train, labels), self._train(train[::-1, :], labels[::-1])]
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        xgtest = xgb.DMatrix(np.asarray(X))
        preds1 = np.argsort(list(self.boosters_[0].predict(xgtest)))
        preds2 = np.argsort(list(self.boosters_[1].predict(xgtest)))
        return np.array(preds1) + np.array(preds2)


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    return Pipeline([("encode", LabelEncodeTogether()), ("model", TwoWayRankBoost())])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    train, held = frame.loc[~test], frame.loc[test]
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    prepare, model = pipeline[:-1], pipeline.steps[-1][1]
    features = prepare.fit_transform(pd.concat([train, held]).drop(columns=[TARGET]))
    model.fit(features[:len(train)], train[TARGET].to_numpy())
    predicted = model.predict(features[len(train):])
    metric = normalized_gini(held[TARGET].to_numpy(), predicted)
    return RunResult(float(metric), held.index.to_numpy(), predicted)
