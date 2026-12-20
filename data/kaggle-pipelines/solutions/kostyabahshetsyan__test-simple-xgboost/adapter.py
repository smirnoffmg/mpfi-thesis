"""CES adapter: Kaggle kernel kostyabahshetsyan/test-simple-xgboost (E70, 04.11.2026).

bosch-production-line-performance: whether a part fails quality control. The kernel's
script re-expressed as a scikit-learn Pipeline; the script itself is not executed. Line
numbers are those of original/test-simple-xgboost.py.

  load     — the shared frame holds train_numeric only; the author merges it with
             train_date and train_categorical on Id (l. 24–33). Those columns belong to
             the part's own row, so they are read here once for the frame's Ids and kept
             as frame columns, in the author's order: numeric, date, categorical.
  rows     — the author reads the first 1000 rows of each training file (nrows=1000,
             l. 24–26); the model is fitted on the first 1000 rows of the training part
             in file order. A row filter typed by hand (04.11 j).
  select   — every value missing becomes 0 (l. 34); for each column, each value is
             replaced by the mean Response of the training rows holding it, and the
             column is kept when the ROC AUC of that encoding on the same rows exceeds
             0.9 (l. 43–51; threshold typed by hand, 04.11 j). Id and Response pass the
             test too and are dropped by the author (l. 55, 60); here they never enter.
             The selection uses the training target only (02.11 c).
  model    — XGBClassifier, max_depth 10, 800 trees, subsample 0.5, learning rate 0.03,
             seed 1337 replaced by the run seed (l. 63–66), on the selected columns with
             0 for missing values.

The author submits hard labels (gbm.predict, l. 67) to an AUC competition; the adapter
scores and returns probabilities, labels at the class share (20.10/5). The author reads
only the first 1000 test rows (l. 28–30); each test row is predicted on its own, so the
whole holdout is scored. Not carried over: printing of the input folder, info() and
timings (l. 19, 35, 40, 41, 52, 62, 64), the submission file (l. 69–71).

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
ROC AUC, predictions are labels at the training part's class share (20.10/5).

Data: the competition's training frame as check-data built it (E65), joined with the
train_date and train_categorical columns of its Ids, cached as <data_dir>/frame.parquet.
"""

import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from ces_runner import kaggle
from ces_runner.adapter import RunResult
from kaggle_frame import cli as frame_cli

NAME = "kostyabahshetsyan/test-simple-xgboost"
COMPETITION = "bosch-production-line-performance"
TASK = "binary"
TARGET = "Response"
METRIC = "roc_auc"
MSS_COLUMNS = ("L1_S24_F1316", "L1_S25_F2877", "L1_S24_F1255")  # 20.10/4
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))
N_ROWS = 1000
AUC_CUT = 0.9
CHUNKSIZE = 50000
SIDE_FILES = ("train_date", "train_categorical")


class TargetMeanSelection(BaseEstimator, TransformerMixin):
    """Lines 34 and 43–60: missing as 0, columns whose per-value target mean has AUC > 0.9."""

    def __init__(self, auc_cut: float = AUC_CUT) -> None:
        self.auc_cut = auc_cut

    def fit(self, X: pd.DataFrame, y: Any) -> "TargetMeanSelection":
        train = _filled(X)
        response = pd.Series(np.asarray(y), index=train.index)
        probs: dict[Any, float] = {}
        cat = []
        for x in train.columns.values:
            for a in train[x].unique():
                probs[a] = response.loc[train[x] == a].mean()
            preds_train = [probs[a] for a in train[x]]
            if roc_auc_score(response, preds_train) > self.auc_cut:
                cat.append(x)
        self.chars_ = cat
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return _filled(X[self.chars_])


def _filled(X: pd.DataFrame) -> pd.DataFrame:
    text = {c: object for c in X.columns if pd.api.types.is_string_dtype(X[c])}
    return X.drop(columns=["Id"], errors="ignore").astype(text).fillna(0)


def _side_columns(ids: pd.Series) -> pd.DataFrame:
    """train_date and train_categorical rows of the given Ids, in the order of `ids`."""
    wanted = set(ids)
    folder = frame_cli.DATA_DIR / COMPETITION / "data"
    tables = []
    for stem in SIDE_FILES:
        text = {"dtype": str} if stem == "train_categorical" else {}
        parts = [
            chunk[chunk["Id"].isin(wanted)]
            for chunk in pd.read_csv(folder / f"{stem}.csv.zip", chunksize=CHUNKSIZE, **text)
        ]
        table = pd.concat(parts)
        table["Id"] = table["Id"].astype(int)
        tables.append(table.set_index("Id").reindex(ids.to_numpy()))
    return pd.concat(tables, axis=1).reset_index(drop=True)


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    frame = pd.concat([frame, _side_columns(frame["Id"])], axis=1)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    model = XGBClassifier(max_depth=10, n_estimators=800, subsample=0.5, learning_rate=0.03,
                          random_state=1337, n_jobs=N_JOBS)
    return Pipeline([("select", TargetMeanSelection()), ("model", model)])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    fit_rows = frame.iloc[np.flatnonzero(~test)[:N_ROWS]]
    held = frame.iloc[np.flatnonzero(test)]
    pipeline.fit(fit_rows.drop(columns=[TARGET]), fit_rows[TARGET].to_numpy())
    probabilities = pipeline.predict_proba(held.drop(columns=[TARGET]))[:, 1]
    metric = roc_auc_score(held[TARGET], probabilities)
    share = float(frame.loc[~test, TARGET].mean())
    labels = kaggle.labels_at_share(probabilities, share)
    return RunResult(float(metric), held.index.to_numpy(), labels)
