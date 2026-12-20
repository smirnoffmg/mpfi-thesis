"""CES adapter: Kaggle kernel xingobar/xgboost-starter (E70 rules, transfer of 05.11.2026).

talkingdata-mobile-user-demographics: the 12 gender-age groups of a phone's owner.
The script's XGBoost model re-expressed as a scikit-learn Pipeline; the script is not
executed. Line numbers are those of original/xgboost-starter.py.

  features — `read_data` (lines 17–65): the number of events of a device (lines 20–22,
             the frame's n_events; a device without events gets -1 from the fill of
             lines 45/53, which the frame holds as 0), the label code of the brand
             (lines 28–30) and of the brand+model string (lines 31–33), -1 for gaps
             (lines 45, 53); the columns in the author's order count, brand, model
             (line 60). The author fits both LabelEncoders on the whole
             phone_brand_device_model table, every Kaggle device; here they are fitted on
             every row of the frame, the training part and the holdout together, as the
             author encodes train and test together. Codes keep the order of the strings,
             so the trees split the devices the same way.
  model    — xgb.train (lines 67–107): multi:softprob, eta 0.1, max_depth 7,
             colsample_bytree 0.8, subsample 0.8, num_class 12, up to 500 rounds, stopping
             after 20 on mlogloss of a 20 % split of the rows it is trained on
             (train_test_split, random_state 42, line 89); the prediction keeps the first
             best_iteration rounds (`ntree_limit = gbm.best_iteration`, line 107, in
             xgboost 3 `iteration_range=(0, best_iteration)`). The author's
             `'random_state': 42` in the booster parameters is xgboost's seed; here the
             run's model seed. The groups are coded alphabetically (line 42), the order of
             the submission columns (line 114).

Behaviour on today's libraries (20.10/7), the same as the E71 check gives the original:
`sklearn.cross_validation` is `sklearn.model_selection`; `ntree_limit` is
`iteration_range`; `'silent'` is no longer a parameter of xgboost and only silenced the log.

Not carried over: the listing of ../input (line 15), prints and timings, the validation
log loss (lines 101–104, printed only), the submission file (lines 111–131).

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
mlogloss as the competition scores it, predictions are the argmax group.

Data: the competition's training frame as check-data built it (E65), cached as
<data_dir>/frame.parquet on first load.
"""

import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.metrics import log_loss
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "xingobar/xgboost-starter"
COMPETITION = "talkingdata-mobile-user-demographics"
TASK = "multiclass"
TARGET = "group"
METRIC = "mlogloss"
MSS_COLUMNS = ("device_model", "n_events", "phone_brand")  # 20.10/4
# The booster settings live inside the wrapper; mpfi moves them by name (PPS).
MODEL_PARAMS = ("model__max_depth", "model__eta")
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))


def _codes(values: pd.Series) -> pd.Series:
    known = values.notna()
    codes = pd.Series(np.nan, index=values.index)
    codes[known] = LabelEncoder().fit_transform(values[known].astype(str))
    return codes


class AuthorFeatures(BaseEstimator, TransformerMixin):
    """read_data over every row it is given: events count and label codes, -1 for gaps."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorFeatures":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        brand_model = X["phone_brand"].str.cat(X["device_model"])
        out = pd.DataFrame(
            {
                "count": X["n_events"].where(X["n_events"] > 0),
                "brand": _codes(X["phone_brand"]),
                "model": _codes(brand_model),
            },
            index=X.index,
        )
        return out.fillna(-1)


class EarlyStoppedXGB(ClassifierMixin, BaseEstimator):
    """Lines 67–107: xgb.train stopping early on a 20 % split of the rows it is given."""

    def __init__(self, eta: float = 0.1, max_depth: int = 7, colsample_bytree: float = 0.8,
                 subsample: float = 0.8, num_boost_round: int = 500,
                 early_stopping_rounds: int = 20, valid_size: float = 0.2,
                 valid_seed: int = 42, random_state: int = 42) -> None:
        self.eta = eta
        self.max_depth = max_depth
        self.colsample_bytree = colsample_bytree
        self.subsample = subsample
        self.num_boost_round = num_boost_round
        self.early_stopping_rounds = early_stopping_rounds
        self.valid_size = valid_size
        self.valid_seed = valid_seed
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y: Any) -> "EarlyStoppedXGB":
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        codes = np.searchsorted(self.classes_, y)
        X_train, X_valid, y_train, y_valid = train_test_split(
            X, codes, test_size=self.valid_size, random_state=self.valid_seed
        )
        params = {
            "objective": "multi:softprob", "eta": self.eta, "max_depth": self.max_depth,
            "colsample_bytree": self.colsample_bytree, "subsample": self.subsample,
            "seed": self.random_state, "num_class": len(self.classes_),
            "eval_metric": "mlogloss", "booster": "gbtree", "nthread": N_JOBS,
        }
        dtrain = xgb.DMatrix(X_train, y_train)
        dvalid = xgb.DMatrix(X_valid, y_valid)
        self.booster_ = xgb.train(
            params, dtrain, self.num_boost_round,
            early_stopping_rounds=self.early_stopping_rounds,
            evals=[(dtrain, "train"), (dvalid, "eval")], verbose_eval=False,
        )
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return self.booster_.predict(
            xgb.DMatrix(X), iteration_range=(0, self.booster_.best_iteration)
        )

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.classes_[self.predict_proba(X).argmax(axis=1)]


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    return Pipeline([("features", AuthorFeatures()), ("model", EarlyStoppedXGB())])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    train, held = frame.loc[~test], frame.loc[test]
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    prepare, model = pipeline[:-1], pipeline.steps[-1][1]
    # The author encodes brands over train and test together (lines 28–33).
    features = prepare.fit_transform(pd.concat([train, held]).drop(columns=[TARGET]))
    model.fit(features.iloc[: len(train)], train[TARGET])
    probabilities = model.predict_proba(features.iloc[len(train):])
    classes = model.classes_
    metric = log_loss(held[TARGET], probabilities, labels=classes)
    return RunResult(
        float(metric), held.index.to_numpy(), classes[probabilities.argmax(axis=1)]
    )
