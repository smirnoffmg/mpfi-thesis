"""CES adapter: Kaggle kernel matteomonzali/xgboost-model (E70, 05.11.2026).

flavours-of-physics: whether a tau decay event is signal (tau -> 3 mu) or background. The
notebook's XGBoost model re-expressed as a scikit-learn Pipeline; the notebook is not
executed. Cell numbers are those of original/xgboost-model.ipynb.

  frame    — the competition's training frame (E65) with the training-only column
             min_ANNmuon (12.10/12 drops it with mass and production) joined back by id
             from training.csv: the author's row filter reads it on training rows only
             (05.11 w, transferred under 02.11 c). It never reaches the model.
  filter   — cell 4: training rows with min_ANNmuon <= 0.4 are dropped (a missing
             value is kept, as DataFrame.drop of the matching index keeps it); the
             holdout is not filtered, as the author's test is not.
  select   — cells 5 and 12: id and SPDhits dropped (min_ANNmuon, mass, production and
             signal are not features here: three are training-only, one is the target).
  model    — cell 7: xgb.train on a DMatrix of the remaining 45 columns, binary:logistic,
             eta 0.4, max_depth 6, min_child_weight 3, subsample 0.5, colsample_bytree 0.7,
             300 rounds; the author's "seed": 2 takes the run's model seed.

Not carried over: the KS and CvM checks (cells 1–3, 8–11) and the gate of cell 12, which
writes the submission only when both pass. They read the competition's auxiliary files
check_agreement.csv and check_correlation.csv, never change a prediction, only whether the
file is written; the E71 original keeps and prints them. On our training part KS fails
(0.0929 at seed 2 > 0.09), so the original writes its submission only through the same
02.11 (e) patch that leaves the gate out here (REVIEW in check.json). Also not
carried over: describe() (cell 6), the ROC curve and histograms (cells 13–18), the
submission file.

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
ROC AUC on the probabilities, predictions are labels at the training part's class share
(20.10/5).

Data: the competition's training frame as check-data built it (E65), plus min_ANNmuon,
cached as <data_dir>/frame.parquet on first load.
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

NAME = "matteomonzali/xgboost-model"
COMPETITION = "flavours-of-physics"
TASK = "binary"
TARGET = "signal"
METRIC = "roc_auc"
MSS_COLUMNS = ("IPSig", "IP", "dira")  # 20.10/4
MODEL_PARAMS = ("max_depth", "min_child_weight")
SPLIT_SEED = kaggle.SPLIT_SEED
FILTER_COLUMN = "min_ANNmuon"
DROP = ["id", "SPDhits", FILTER_COLUMN]

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    source = Path(kaggle.frame_cli.DATA_DIR) / COMPETITION / "data" / "training.csv.zip"
    extra = pd.read_csv(source, usecols=["id", FILTER_COLUMN])
    frame = frame.merge(extra, on="id", how="left", validate="one_to_one")
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


class DropColumns(BaseEstimator, TransformerMixin):
    def __init__(self, columns: list[str] | None = None) -> None:
        self.columns = columns

    def fit(self, X: pd.DataFrame, y: Any = None) -> "DropColumns":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return X.drop(columns=self.columns or [], errors="ignore")


class AuthorXGB(ClassifierMixin, BaseEstimator):
    """Cell 7: the author's xgb.train call on a DMatrix, 300 rounds."""

    def __init__(self, n_trees: int = 300, eta: float = 0.4, max_depth: int = 6,
                 min_child_weight: float = 3, subsample: float = 0.5,
                 colsample_bytree: float = 0.7, random_state: int = 2) -> None:
        self.n_trees = n_trees
        self.eta = eta
        self.max_depth = max_depth
        self.min_child_weight = min_child_weight
        self.subsample = subsample
        self.colsample_bytree = colsample_bytree
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y: Any) -> "AuthorXGB":
        self.classes_ = np.unique(y)
        params = {"objective": "binary:logistic", "eta": self.eta, "max_depth": self.max_depth,
                  "min_child_weight": self.min_child_weight, "subsample": self.subsample,
                  "colsample_bytree": self.colsample_bytree, "seed": self.random_state,
                  "nthread": N_JOBS}
        self.booster_ = xgb.train(params, xgb.DMatrix(X, y), self.n_trees)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        positive = self.booster_.predict(xgb.DMatrix(X)).reshape(-1,)
        return np.column_stack([1 - positive, positive])

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.classes_[(self.predict_proba(X)[:, 1] >= 0.5).astype(int)]


def build_pipeline() -> Pipeline:
    return Pipeline([("select", DropColumns(list(DROP))), ("model", AuthorXGB())])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    train, held = frame.loc[~test], frame.loc[test]
    train = train.drop(train[train[FILTER_COLUMN] <= 0.4].index)
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    pipeline.fit(train.drop(columns=[TARGET]), train[TARGET])
    probabilities = pipeline.predict_proba(held.drop(columns=[TARGET]))[:, 1]
    metric = roc_auc_score(held[TARGET], probabilities)
    labels = kaggle.labels_at_share(probabilities, float(frame.loc[~test, TARGET].mean()))
    return RunResult(float(metric), held.index.to_numpy(), labels)
