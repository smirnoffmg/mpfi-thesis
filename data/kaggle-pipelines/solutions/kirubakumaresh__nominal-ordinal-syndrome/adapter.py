"""CES adapter: Kaggle kernel kirubakumaresh/nominal-ordinal-syndrome (E70, 05.11.2026).

liberty-mutual-group-property-inspection-prediction: the Hazard score of a property,
scored by normalized Gini. The script's model re-expressed as a scikit-learn Pipeline;
the script is not executed. Line numbers are those of nominal-ordinal-syndrome.py.

  encode — Id as the index (line 67 reads it as index_col=0), Hazard taken apart (71–72),
           T2_V10, T2_V7, T1_V13 and T1_V10 dropped (78–86); the remaining columns kept
           as they are for the second model and, as `le_` copies, coded column by column
           by a LabelEncoder fitted on the training and test values together, then cast
           to float (92–103). Fitted on every row at once, training part first, as in
           `run`, because the author fits each encoder on train and test together.
  model  — 0.6 × the boosters on the label codes + 0.4 × the boosters on the
           DictVectorizer one-hot matrix (lines 106–120); DictVectorizer fitted on the
           training rows (113–115). Each pair is the author's xgboost_pred (19–64):
           xgb.train with reg:linear (today reg:squarederror), eta 0.01, min_child_weight 5,
           subsample 0.8, colsample_bytree 0.8, scale_pos_weight 1, max_depth 8, up to
           10000 rounds stopping after 50 on the first 4000 training rows by position;
           then the rows reversed, log(Hazard) as label, the (new) first 4000 rows for
           stopping; preds1 × 2.6 + preds2 × 7.4.

Not carried over: the submission file (line 125); `columns` (line 88) is unused.

Seeds: the author sets none, so xgboost's library default seed 0 drives every booster;
here the library default seed is replaced by the run's model seed (seed 0 is the
author's run). The validation rows (first 4000 by position) are fixed by the author.

Today's libraries (20.10/7): xgboost 3.4.1 still takes reg:linear as a deprecated alias
of reg:squarederror, spelled here by its current name; `silent` is unused (the original
only warns); params passed as a dict. The native Booster.predict after early stopping
uses every tree grown (the best round + 50), as the author's xgboost did. The blend
adds the raw-Hazard boosters to the log-Hazard ones, as written: only ranks are scored.

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), a random
fifth for regression; metric normalized Gini (the competition's), predictions are the
blended scores (only their rank counts).
"""

import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn import preprocessing
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin
from sklearn.feature_extraction import DictVectorizer
from sklearn.pipeline import Pipeline

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "kirubakumaresh/nominal-ordinal-syndrome"
COMPETITION = "liberty-mutual-group-property-inspection-prediction"
TASK = "regression"
TARGET = "Hazard"
ID = "Id"
METRIC = "normalized_gini"
MSS_COLUMNS = ("T1_V2", "T1_V1", "T1_V11")  # 20.10/4
# The booster settings live inside the blend; mpfi moves them by name (PPS).
MODEL_PARAMS = ("max_depth", "min_child_weight")
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))
DROPPED = ["T2_V10", "T2_V7", "T1_V13", "T1_V10"]
OFFSET = 4000
NUM_ROUNDS = 10000


def _gini(y: np.ndarray, p: np.ndarray) -> float:
    rows = np.asarray(np.c_[y, p, np.arange(len(y))], dtype=float)
    rows = rows[np.lexsort((rows[:, 2], -rows[:, 1]))]
    return float((rows[:, 0].cumsum().sum() / rows[:, 0].sum() - (len(y) + 1) / 2) / len(y))


def normalized_gini(y: np.ndarray, p: np.ndarray) -> float:
    return _gini(y, p) / _gini(y, y)


class AuthorEncode(BaseEstimator, TransformerMixin):
    """Lines 67–103 over every row given: raw columns plus their `le_` label codes."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorEncode":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        raw = X.set_index(ID).drop(columns=DROPPED)
        values = np.array(raw)
        for i in range(values.shape[1]):
            lbl = preprocessing.LabelEncoder()
            lbl.fit(list(values[:, i]))
            values[:, i] = lbl.transform(values[:, i])
        codes = pd.DataFrame(values.astype(float), index=raw.index,
                             columns=["le_" + c for c in raw.columns])
        return pd.concat([raw, codes], axis=1)


def xgboost_pred(train: Any, labels: np.ndarray, test: Any, params: dict[str, Any]) -> np.ndarray:
    """Lines 19–64."""
    xgtest = xgb.DMatrix(test)
    xgtrain = xgb.DMatrix(train[OFFSET:, :], label=labels[OFFSET:])
    xgval = xgb.DMatrix(train[:OFFSET, :], label=labels[:OFFSET])
    watchlist = [(xgtrain, 'train'), (xgval, 'val')]
    model = xgb.train(params, xgtrain, NUM_ROUNDS, watchlist, early_stopping_rounds=50,
                      verbose_eval=False)
    preds1 = model.predict(xgtest)

    train = train[::-1, :]
    labels = np.log(labels[::-1])
    xgtrain = xgb.DMatrix(train[OFFSET:, :], label=labels[OFFSET:])
    xgval = xgb.DMatrix(train[:OFFSET, :], label=labels[:OFFSET])
    watchlist = [(xgtrain, 'train'), (xgval, 'val')]
    model = xgb.train(params, xgtrain, NUM_ROUNDS, watchlist, early_stopping_rounds=50,
                      verbose_eval=False)
    preds2 = model.predict(xgtest)
    return preds1 * 2.6 + preds2 * 7.4


class AuthorBlend(RegressorMixin, BaseEstimator):
    """Lines 106–120: label-code boosters and one-hot boosters, 0.6/0.4."""

    def __init__(self, max_depth: int = 8, min_child_weight: int = 5, random_state: int = 0) -> None:
        self.max_depth = max_depth
        self.min_child_weight = min_child_weight
        self.random_state = random_state

    def _params(self) -> dict[str, Any]:
        return {"objective": "reg:squarederror", "eta": 0.01,
                "min_child_weight": self.min_child_weight, "subsample": 0.8,
                "colsample_bytree": 0.8, "scale_pos_weight": 1.0,
                "max_depth": self.max_depth, "seed": self.random_state, "nthread": N_JOBS}

    @staticmethod
    def _split(X: pd.DataFrame) -> tuple[np.ndarray, pd.DataFrame]:
        codes = [c for c in X.columns if c.startswith("le_")]
        return X[codes].to_numpy(dtype=float), X.drop(columns=codes)

    def fit(self, X: pd.DataFrame, y: Any) -> "AuthorBlend":
        codes, raw = self._split(X)
        self.codes_ = codes
        self.labels_ = np.asarray(y)
        self.vec_ = DictVectorizer()
        self.onehot_ = self.vec_.fit_transform(raw.T.to_dict().values())
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        codes, raw = self._split(X)
        params = self._params()
        preds1 = xgboost_pred(self.codes_, self.labels_, codes, params)
        onehot = self.vec_.transform(raw.T.to_dict().values())
        preds2 = xgboost_pred(self.onehot_, self.labels_, onehot, params)
        return 0.6 * preds1 + 0.4 * preds2


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    return Pipeline([("encode", AuthorEncode()), ("model", AuthorBlend())])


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
    return RunResult(metric, held.index.to_numpy(), predicted)
