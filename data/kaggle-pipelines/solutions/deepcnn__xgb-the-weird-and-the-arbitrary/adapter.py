"""CES adapter: Kaggle kernel deepcnn/xgb-the-weird-and-the-arbitrary (E70, 01.11.2026).

liberty-mutual-group-property-inspection-prediction: the hazard score of a property
inspection, scored by normalized Gini. The script's blend of XGBoost models
re-expressed as a scikit-learn Pipeline; the script is not executed. Line numbers are
those of xgb-the-weird-and-the-arbitrary.py.

  drop     — T2_V10, T2_V7, T1_V13 and T1_V10 dropped (lines 79–87); Id is the index of
             the author's frames (index_col=0, lines 68–69), never a feature. The drop
             goes before both encodings: train_s is the same frame as train (line 75),
             so the inplace drops reach the frame of model 2 too.
  codes    — every remaining column label encoded over train and test rows together
             (lines 93–101), numeric columns included, then as float (lines 103–104).
             Like the author's lbl.fit on train + test, it is fitted on every row at
             once: run passes the training part and the holdout. The raw columns ride
             along for the second encoding.
  model    — two runs of xgboost_pred (lines 19–65), each the sum preds1**1.4 +
             preds2**8.6 of two xgb.train boosters (reg:linear, eta 0.005,
             min_child_weight 6, subsample 0.7, colsample_bytree 0.7, max_depth 9, up to
             10000 rounds, early stopping after 120 on the first 4000 rows; the second
             booster on the rows reversed and log of the target, stopping on the first
             4000 reversed rows) predicting with ntree_limit=best_iteration, i.e. one tree
             short of the best (lines 46, 59). The first run takes the label codes
             (line 107), the second a DictVectorizer of the raw columns fitted on the
             training rows only (lines 111–118). The blend 0.47·p1**0.05 + 0.53·p2**0.05
             (line 121) is the prediction; it is a rank score, not a hazard.

The author sets no seed: xgboost's default seed 0 is the model seed here, and every
booster takes it. Not carried over: the submission file (lines 124–126).

Behaviour on today's libraries (20.10/7), the same as the E71 check gives the original:
xgboost 3 takes reg:linear as the old name of reg:squarederror and ignores silent;
ntree_limit=best_iteration is iteration_range=(0, best_iteration), the same trees;
the watchlist goes by name (evals). Histogram trees (xgboost's default since 2.0)
where the author's xgboost grew exact ones.

Evaluation (20.10/2): the competition's shared holdout, a fifth of the rows
(`ces_runner.kaggle`); metric normalized Gini, predictions the blend's scores.

Data: the competition's training frame as check-data built it (E65), cached as
<data_dir>/frame.parquet on first load.
"""

import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin
from sklearn.feature_extraction import DictVectorizer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "deepcnn/xgb-the-weird-and-the-arbitrary"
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
CODE = "code:"

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))


def gini(actual: Any, pred: Any) -> float:
    rows = np.asarray(np.c_[actual, pred, np.arange(len(actual))], dtype=float)
    rows = rows[np.lexsort((rows[:, 2], -1 * rows[:, 1]))]
    total = rows[:, 0].sum()
    return float((rows[:, 0].cumsum().sum() / total - (len(actual) + 1) / 2.0) / len(actual))


def normalized_gini(actual: Any, pred: Any) -> float:
    return gini(actual, pred) / gini(actual, actual)


class AuthorDrop(BaseEstimator, TransformerMixin):
    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorDrop":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return X.drop(columns=[KEY, *DROPPED], errors="ignore")


class LabelCodes(BaseEstimator, TransformerMixin):
    """Lines 93–104 over every row it is given; the raw columns are kept beside the codes."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "LabelCodes":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        raw = X.drop(columns=[c for c in X.columns if str(c).startswith(CODE)])
        values = np.array(raw.astype(object))
        codes = np.empty(values.shape, dtype=float)
        for i in range(values.shape[1]):
            codes[:, i] = LabelEncoder().fit_transform(list(values[:, i]))
        coded = pd.DataFrame(codes, index=raw.index, columns=[CODE + str(c) for c in raw.columns])
        return pd.concat([raw, coded], axis=1)


class WeirdBlend(RegressorMixin, BaseEstimator):
    """Lines 19–65 and 107–121: xgboost_pred on the label codes and on a DictVectorizer."""

    def __init__(self, random_state: int = 0, max_depth: int = 9, min_child_weight: float = 6,
                 offset: int = 4000, num_rounds: int = 10000,
                 early_stopping_rounds: int = 120) -> None:
        self.random_state = random_state
        self.max_depth = max_depth
        self.min_child_weight = min_child_weight
        self.offset = offset
        self.num_rounds = num_rounds
        self.early_stopping_rounds = early_stopping_rounds

    def _params(self) -> dict[str, Any]:
        return {"objective": "reg:linear", "eta": 0.005, "min_child_weight": self.min_child_weight,
                "subsample": 0.7, "colsample_bytree": 0.7, "scale_pos_weight": 1, "silent": 1,
                "max_depth": self.max_depth, "seed": self.random_state, "nthread": N_JOBS}

    def _booster(self, train: Any, labels: np.ndarray) -> xgb.Booster:
        off = self.offset
        xgtrain = xgb.DMatrix(train[off:, :], label=labels[off:])
        xgval = xgb.DMatrix(train[:off, :], label=labels[:off])
        watchlist = [(xgtrain, "train"), (xgval, "val")]
        return xgb.train(list(self._params().items()), xgtrain, self.num_rounds, evals=watchlist,
                         early_stopping_rounds=self.early_stopping_rounds, verbose_eval=False)

    def _pair(self, train: Any, labels: np.ndarray) -> tuple[xgb.Booster, xgb.Booster]:
        first = self._booster(train, labels)
        second = self._booster(train[::-1, :], np.log(labels[::-1]))
        return first, second

    @staticmethod
    def _predict(pair: tuple[xgb.Booster, xgb.Booster], test: Any) -> np.ndarray:
        xgtest = xgb.DMatrix(test)
        p1, p2 = (m.predict(xgtest, iteration_range=(0, m.best_iteration)) for m in pair)
        return p1**1.4 + p2**8.6

    @staticmethod
    def _split(X: pd.DataFrame) -> tuple[np.ndarray, list[dict[str, Any]]]:
        coded = [c for c in X.columns if str(c).startswith(CODE)]
        raw = X.drop(columns=coded)
        return X[coded].to_numpy(dtype=float), raw.astype(object).to_dict("records")

    def fit(self, X: pd.DataFrame, y: Any) -> "WeirdBlend":
        labels = np.asarray(y, dtype=float)
        codes, records = self._split(X)
        self.vectorizer_ = DictVectorizer()
        vectors = self.vectorizer_.fit_transform(records)
        self.codes_pair_ = self._pair(codes, labels)
        self.vector_pair_ = self._pair(vectors, labels)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        codes, records = self._split(X)
        preds1 = self._predict(self.codes_pair_, codes)
        preds2 = self._predict(self.vector_pair_, self.vectorizer_.transform(records))
        return 0.47 * (preds1**0.05) + 0.53 * (preds2**0.05)


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    return Pipeline([("drop", AuthorDrop()), ("codes", LabelCodes()), ("model", WeirdBlend())])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    train, held = frame.loc[~test], frame.loc[test]
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    prepare, model = pipeline[:-1], pipeline.steps[-1][1]
    features = prepare.fit_transform(pd.concat([train, held]).drop(columns=[TARGET]))
    model.fit(features.iloc[:len(train)], train[TARGET].to_numpy())
    predicted = model.predict(features.iloc[len(train):])
    metric = normalized_gini(held[TARGET].to_numpy(), predicted)
    return RunResult(float(metric), held.index.to_numpy(), predicted)
