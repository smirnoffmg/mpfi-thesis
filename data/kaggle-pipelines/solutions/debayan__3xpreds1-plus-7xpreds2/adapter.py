"""CES adapter: Kaggle kernel debayan/3xpreds1-plus-7xpreds2 (E70, 06.11.2026).

liberty-mutual-group-property-inspection-prediction: the hazard score of a property,
scored by normalized Gini. The script's model re-expressed as a scikit-learn Pipeline;
the script is not executed. Line numbers are those of 3xpreds1-plus-7xpreds2.py.

  encode — the author drops T2_V10, T2_V7, T1_V13 and T1_V10 (lines 21–30), turns both
           tables into numpy arrays (lines 36–37) and label encodes every column, the
           numeric ones too, with a LabelEncoder fitted on the training and test values
           together (lines 40–44), then casts to float (lines 46–47). Like the author's
           train + test lists, it is fitted on every row at once: the training part
           first, the holdout after (`first_part` rows).
  model  — two xgboost boosters (xgb.train, reg:linear, eta 0.01, min_child_weight 5,
           subsample 0.8, colsample_bytree 0.8, max_depth 8; lines 49–57), each with up
           to 2000 rounds and early stopping after 50 on the first 5000 rows of the
           training part in the order given (lines 60–72): the first on Hazard as it is,
           the second on the rows reversed and log(Hazard) (lines 78–86). The submission
           is 2.6 * preds1 + 7.4 * preds2 (line 91).

Seeds: the author sets none; xgboost's default seed 0 is replaced by the run's seed
(the author's run is seed 0). The 5000 stopping rows are fixed by position, as written.

Behaviour on today's libraries (20.10/7), the same as the E71 check gives the original:
reg:linear is today's reg:squarederror; Booster.predict without arguments predicts with
every fitted tree, not the best iteration, in both. The author's "silent": 1 is unknown to
xgboost 3 and does nothing; here verbosity 0 only quiets the log. The watchlist's
training score is computed every round as in the script; it changes nothing.
Not carried over: the CSV of the submission (line 95).

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
normalized Gini, predictions are the blended scores.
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

NAME = "debayan/3xpreds1-plus-7xpreds2"
COMPETITION = "liberty-mutual-group-property-inspection-prediction"
TASK = "regression"
TARGET = "Hazard"
METRIC = "normalized_gini"
MSS_COLUMNS = ("T1_V2", "T1_V1", "T1_V11")  # 20.10/4
# The booster settings live inside the blend; mpfi moves them by name (PPS).
MODEL_PARAMS = ("max_depth", "min_child_weight")
SPLIT_SEED = kaggle.SPLIT_SEED
KEY = "Id"
DROPPED = ["T2_V10", "T2_V7", "T1_V13", "T1_V10"]
OFFSET = 5000
NUM_ROUNDS = 2000

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))


def _gini(y: np.ndarray, p: np.ndarray) -> float:
    rows = np.asarray(np.c_[y, p, np.arange(len(y))], dtype=float)
    rows = rows[np.lexsort((rows[:, 2], -rows[:, 1]))]
    return float((rows[:, 0].cumsum().sum() / rows[:, 0].sum() - (len(y) + 1) / 2) / len(y))


def normalized_gini(y: np.ndarray, p: np.ndarray) -> float:
    return _gini(y, p) / _gini(y, y)


class LabelEncodeAll(BaseEstimator, TransformerMixin):
    """Lines 21–47: every column label encoded over training and test values together."""

    def __init__(self, first_part: int = 0) -> None:
        self.first_part = first_part

    def fit(self, X: pd.DataFrame, y: Any = None) -> "LabelEncodeAll":
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        cut = self.first_part or len(X)
        frame = X.drop(columns=[KEY, *DROPPED], errors="ignore")
        train = np.array(frame.iloc[:cut])
        test = np.array(frame.iloc[cut:])
        for i in range(train.shape[1]):
            lbl = preprocessing.LabelEncoder()
            lbl.fit(list(train[:, i]) + list(test[:, i]))
            train[:, i] = lbl.transform(train[:, i])
            if len(test):
                test[:, i] = lbl.transform(test[:, i])
        return np.concatenate([train.astype(float), test.astype(float)])


class TwoBoosterBlend(RegressorMixin, BaseEstimator):
    """Lines 49–91: Hazard and log(Hazard) on the reversed rows, blended 2.6 / 7.4."""

    def __init__(self, eta: float = 0.01, min_child_weight: float = 5, subsample: float = 0.8,
                 colsample_bytree: float = 0.8, max_depth: int = 8, random_state: int = 0) -> None:
        self.eta = eta
        self.min_child_weight = min_child_weight
        self.subsample = subsample
        self.colsample_bytree = colsample_bytree
        self.max_depth = max_depth
        self.random_state = random_state

    def _params(self) -> list[tuple[str, Any]]:
        params: dict[str, Any] = {
            "objective": "reg:linear", "eta": self.eta, "min_child_weight": self.min_child_weight,
            "subsample": self.subsample, "colsample_bytree": self.colsample_bytree,
            "scale_pos_weight": 1.0, "max_depth": self.max_depth,
            "seed": self.random_state, "nthread": N_JOBS, "verbosity": 0,
        }
        return list(params.items())

    def _train(self, train: np.ndarray, labels: np.ndarray) -> xgb.Booster:
        xgtrain = xgb.DMatrix(train[OFFSET:, :], label=labels[OFFSET:])
        xgval = xgb.DMatrix(train[:OFFSET, :], label=labels[:OFFSET])
        watchlist = [(xgtrain, "train"), (xgval, "val")]
        return xgb.train(self._params(), xgtrain, NUM_ROUNDS, watchlist,
                         early_stopping_rounds=50, verbose_eval=False)

    def fit(self, X: np.ndarray, y: Any) -> "TwoBoosterBlend":
        labels = np.asarray(y, dtype=float)
        self.first_ = self._train(X, labels)
        self.second_ = self._train(X[::-1, :], np.log(labels[::-1]))
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        xgtest = xgb.DMatrix(X)
        preds1 = self.first_.predict(xgtest)
        preds2 = self.second_.predict(xgtest)
        return preds1 * 2.6 + preds2 * 7.4


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    return Pipeline([("encode", LabelEncodeAll()), ("model", TwoBoosterBlend())])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    train, held = frame.loc[~test], frame.loc[test]
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    if "encode" in pipeline.named_steps:
        pipeline.set_params(encode__first_part=len(train))
    prepare, model = pipeline[:-1], pipeline.steps[-1][1]
    features = prepare.fit_transform(pd.concat([train, held]).drop(columns=[TARGET]))
    model.fit(features[: len(train)], train[TARGET].to_numpy())
    predicted = model.predict(features[len(train):])
    metric = normalized_gini(held[TARGET].to_numpy(), predicted)
    return RunResult(float(metric), held.index.to_numpy(), predicted)
