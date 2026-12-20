"""CES adapter: Kaggle kernel apapiu/a-linear-boosted-model-on-apps-and-labels (E70, 03.11.2026).

talkingdata-mobile-user-demographics: the 12 gender-age groups of a phone's owner.
The notebook's model re-expressed as a scikit-learn Pipeline; the notebook is not
executed. Cell numbers are those of the .ipynb.

  frame    — the competition's training frame (E65) with two columns of the author's
             data: `apps`, the app_ids a device ran in any event (cells 3, 11:
             app_events joined to events by event_id, grouped by device and app), and
             `labels`, the label_ids of those apps (cells 15–16: app_labels of the apps
             that occur in app_events). Both are lists, space-separated; they are read
             from the competition's side tables and not fitted to anything, so they are
             columns of the frame; MSS disturbs the competition's own columns (20.10/4).
  features — one-hot brand (cell 7), brand+model string (cell 9, `str.cat`), bag of
             apps (cell 13) and bag of labels (cell 17), stacked in that order into one
             sparse matrix (cell 19). Each block's columns are the sorted values, as
             LabelEncoder orders them; here the values come from the training part. The
             author's encoders saw every phone, app and label of all tables: a column no
             training row has stays at weight 0 in gblinear, so it changes nothing.
  model    — xgboost gblinear, multi:softprob, eta 0.1, alpha 4, lambda 0, seed 1233,
             25 rounds (cells 22–25, 31); classes are the sorted groups (cell 22).

Not carried over: plots and imports only (cell 1), the 5-fold xgb.cv printout (cell 26),
the RandomForestClassifier the author constructs but never fits (cell 29), the
submission file (cells 33–35).

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
mlogloss, predictions are the argmax group.

Data: the competition's training frame as check-data built it (E65) with `apps` and
`labels` from app_events.csv, events.csv and app_labels.csv, cached as
<data_dir>/frame.parquet on first load.
"""

import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.sparse import csr_matrix, hstack
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.metrics import log_loss
from sklearn.pipeline import Pipeline

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "apapiu/a-linear-boosted-model-on-apps-and-labels"
COMPETITION = "talkingdata-mobile-user-demographics"
TASK = "multiclass"
TARGET = "group"
METRIC = "mlogloss"
MSS_COLUMNS = ("device_model", "n_events", "phone_brand")  # 20.10/4
# The booster's settings live inside the wrapper; mpfi moves them by name (PPS).
MODEL_PARAMS = ("eta", "alpha")
SPLIT_SEED = kaggle.SPLIT_SEED
KEY = "device_id"

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))


def _side_lists(folder: Path, devices: pd.Index) -> pd.DataFrame:
    events = pd.read_csv(folder / "events.csv.zip", usecols=["event_id", KEY], index_col="event_id")
    appevents = pd.read_csv(folder / "app_events.csv.zip", usecols=["event_id", "app_id"])
    applabels = pd.read_csv(folder / "app_labels.csv.zip")
    applabels = applabels.loc[applabels.app_id.isin(appevents.app_id.unique())]
    deviceapps = (
        appevents.merge(events, how="left", left_on="event_id", right_index=True)[[KEY, "app_id"]]
        .drop_duplicates()
    )
    deviceapps = deviceapps.loc[deviceapps[KEY].isin(devices)]
    devicelabels = deviceapps.merge(applabels)[[KEY, "label_id"]].drop_duplicates()

    def joined(table: pd.DataFrame, column: str) -> pd.Series:
        return table.sort_values(column).groupby(KEY)[column].agg(
            lambda values: " ".join(map(str, values))
        )

    out = pd.DataFrame(index=devices)
    out["apps"] = joined(deviceapps, "app_id")
    out["labels"] = joined(devicelabels, "label_id")
    return out.fillna("")


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    folder = Path(kaggle.frame_cli.DATA_DIR) / COMPETITION / "data"
    side = _side_lists(folder, pd.Index(frame[KEY].unique(), name=KEY))
    frame = frame.merge(side, left_on=KEY, right_index=True, how="left")
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def _tokens(column: pd.Series) -> list[list[int]]:
    return [[int(v) for v in s.split()] for s in column.fillna("").astype(str)]


def _one_hot(values: list[Any], vocabulary: dict[Any, int]) -> csr_matrix:
    rows = [i for i, v in enumerate(values) if v in vocabulary]
    cols = [vocabulary[values[i]] for i in rows]
    return csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(values), len(vocabulary)))


def _bag(lists: list[list[int]], vocabulary: dict[int, int]) -> csr_matrix:
    rows = [i for i, items in enumerate(lists) for v in items if v in vocabulary]
    cols = [vocabulary[v] for items in lists for v in items if v in vocabulary]
    return csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(lists), len(vocabulary)))


class BrandModelAppsLabels(BaseEstimator, TransformerMixin):
    """Cells 7–19: one-hot brand and brand+model, bags of apps and labels, stacked."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "BrandModelAppsLabels":
        brand, model = self._strings(X)
        self.brands_ = {v: i for i, v in enumerate(sorted(set(brand)))}
        self.models_ = {v: i for i, v in enumerate(sorted(set(model)))}
        self.apps_ = {v: i for i, v in enumerate(sorted({a for l in _tokens(X["apps"]) for a in l}))}
        self.labels_ = {
            v: i for i, v in enumerate(sorted({a for l in _tokens(X["labels"]) for a in l}))
        }
        return self

    @staticmethod
    def _strings(X: pd.DataFrame) -> tuple[list[str], list[str]]:
        brand = X["phone_brand"].astype(str)
        return list(brand), list(brand.str.cat(X["device_model"].astype(str)))

    def transform(self, X: pd.DataFrame) -> csr_matrix:
        brand, model = self._strings(X)
        return hstack(
            (
                _one_hot(brand, self.brands_),
                _one_hot(model, self.models_),
                _bag(_tokens(X["apps"]), self.apps_),
                _bag(_tokens(X["labels"]), self.labels_),
            ),
            format="csr",
        )


class LinearBooster(ClassifierMixin, BaseEstimator):
    """Cells 22–25, 31: xgb.train with the gblinear booster on the label-encoded groups."""

    def __init__(self, eta: float = 0.1, alpha: float = 4.0, reg_lambda: float = 0.0,
                 num_boost_round: int = 25, random_state: int = 1233) -> None:
        self.eta = eta
        self.alpha = alpha
        self.reg_lambda = reg_lambda
        self.num_boost_round = num_boost_round
        self.random_state = random_state

    def fit(self, X: Any, y: Any) -> "LinearBooster":
        self.classes_, codes = np.unique(np.asarray(y), return_inverse=True)
        params = {
            "eta": self.eta, "booster": "gblinear", "objective": "multi:softprob",
            "alpha": self.alpha, "lambda": self.reg_lambda, "seed": self.random_state,
            "num_class": len(self.classes_), "eval_metric": "mlogloss", "nthread": N_JOBS,
            "verbosity": 0,
        }
        self.booster_ = xgb.train(params, xgb.DMatrix(X, codes), num_boost_round=self.num_boost_round)
        return self

    def predict_proba(self, X: Any) -> np.ndarray:
        return self.booster_.predict(xgb.DMatrix(X))

    def predict(self, X: Any) -> np.ndarray:
        return self.classes_[self.predict_proba(X).argmax(axis=1)]


def build_pipeline() -> Pipeline:
    return Pipeline([("features", BrandModelAppsLabels()), ("model", LinearBooster())])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    features = frame.drop(columns=[TARGET])
    pipeline.fit(features.loc[~test], frame.loc[~test, TARGET])
    probabilities = pipeline.predict_proba(features.loc[test])
    classes = pipeline.classes_
    metric = log_loss(frame.loc[test, TARGET], probabilities, labels=classes)
    return RunResult(
        float(metric), frame.index[test].to_numpy(), classes[probabilities.argmax(axis=1)]
    )
