"""CES adapter: Kaggle kernel hugedin/springleaf-marketing-response (E71 transfer, 05.11.2026).

springleaf-marketing-response: whether a customer responds to a mailing. The notebook's
XGBoost model re-expressed as a scikit-learn Pipeline; the notebook is not executed.
Cell numbers are those of the .ipynb (the code cells 19–22 are string literals, an earlier
attempt that never runs).

  select   — every column with more than one missing value in the training table is
             dropped (cells 3–5; the threshold is the author's, the missing counts are
             taken on the rows the pipeline is fitted on, as the author took them on train).
  encode   — VAR_0001 and VAR_1934 become one 0/1 column per value (cells 11, 15);
             VAR_0005 becomes four columns 0005C/0005B/0005N/0005S that all carry the map
             of C (cell 13: the author copied the C map into all four lines — kept); the
             source columns are removed, the new ones appended in the author's order;
             gaps, a value outside the author's maps included, are -1 (cell 17).
  features — every column but the first (ID) and the last (the target), cell 24.
  model    — 20000 training rows drawn at random (cell 25, unseeded in the notebook:
             here the run seed, 01.11 a), then xgb.train with max_depth 2, eta 1,
             binary:logistic, 20 rounds (cell 25); the score of the test rows is the
             booster's probability. The author predicts in batches of len/10000 rows
             (".loc" slices, both ends included) because of Kaggle's memory limit; each
             row's prediction does not depend on its batch, so here all rows are predicted
             at once. The batch loop of the author fails on a test table under 10000
             rows (range step 0); the shared holdout has 20000.

Seeds: the row sample takes the run seed (01.11 a); xgboost's default seed 0 is replaced
by the run seed. Not carried over: the display cells (2, 4, 6–10, 12, 14, 16, 18), the
string cells 19–22 and the submission file.

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
ROC AUC, predictions are labels at the training part's class share (20.10/5).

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
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "hugedin/springleaf-marketing-response"
COMPETITION = "springleaf-marketing-response"
TASK = "binary"
TARGET = "target"
METRIC = "roc_auc"
MSS_COLUMNS = ("VAR_1082", "VAR_1180", "VAR_1081")  # 20.10/4
# The booster settings live inside the wrapper; mpfi moves them by name (PPS).
MODEL_PARAMS = ("max_depth", "num_round")
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))

# column -> [(new column, {value: 0/1})], cells 11, 13, 15 as written
ONE_HOT = {
    "VAR_0001": [
        ("0001H", {"H": 1, "R": 0, "Q": 0}),
        ("0001R", {"H": 0, "R": 1, "Q": 0}),
        ("0001Q", {"H": 0, "R": 0, "Q": 1}),
    ],
    "VAR_0005": [
        (name, {"C": 1, "B": 0, "N": 0, "S": 0}) for name in ("0005C", "0005B", "0005N", "0005S")
    ],
    "VAR_1934": [
        (f"1934_{v}", {k: int(k == v) for k in ("IAPS", "RCC", "BRANCH", "MOBILE", "CSC")})
        for v in ("IAPS", "RCC", "BRANCH", "MOBILE", "CSC")
    ],
}


class AuthorFeatures(BaseEstimator, TransformerMixin):
    """Cells 3–17 and 24: drop gappy columns, one-hot three text columns, fill -1."""

    def __init__(self, max_missing: int = 1) -> None:
        self.max_missing = max_missing

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorFeatures":
        missing = X.isnull().sum()
        self.dropped_ = list(missing[missing > self.max_missing].index)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.drop(columns=self.dropped_)
        for column, maps in ONE_HOT.items():
            for name, mapping in maps:
                df[name] = df[column].map(mapping)
            df = df.drop(columns=[column])
        df = df.fillna(-1)
        return df[df.columns[1:]]


class SampledXGB(ClassifierMixin, BaseEstimator):
    """Cell 25: xgb.train on a random sample of the training rows."""

    def __init__(self, n_rows: int = 20000, max_depth: int = 2, eta: float = 1.0,
                 num_round: int = 20, random_state: int = 0) -> None:
        self.n_rows = n_rows
        self.max_depth = max_depth
        self.eta = eta
        self.num_round = num_round
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y: Any) -> "SampledXGB":
        y = pd.Series(np.asarray(y), index=X.index)
        self.classes_ = np.unique(y)
        rows = X.sample(n=self.n_rows, random_state=self.random_state)
        params = {"max_depth": self.max_depth, "eta": self.eta,
                  "objective": "binary:logistic", "eval_metric": "auc",
                  "seed": self.random_state, "nthread": N_JOBS}
        dtrain = xgb.DMatrix(rows.values, label=y.loc[rows.index].values)
        self.booster_ = xgb.train(params, dtrain, self.num_round)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        positive = self.booster_.predict(xgb.DMatrix(X.values))
        return np.column_stack([1 - positive, positive])

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.classes_[(self.predict_proba(X)[:, 1] >= 0.5).astype(int)]


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    return Pipeline([("features", AuthorFeatures()), ("model", SampledXGB())])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    features = frame.drop(columns=[TARGET])
    pipeline.fit(features.loc[~test], frame.loc[~test, TARGET])
    probabilities = pipeline.predict_proba(features.loc[test])[:, 1]
    metric = roc_auc_score(frame.loc[test, TARGET], probabilities)
    labels = kaggle.labels_at_share(probabilities, float(frame.loc[~test, TARGET].mean()))
    return RunResult(float(metric), frame.index[test].to_numpy(), labels)
