"""CES adapter: Kaggle kernel joconnor/python-xgboost-starter-0-209-public-mcc (E70, 05.11.2026).

bosch-production-line-performance: whether a part fails quality control. The notebook's
model re-expressed as a scikit-learn Pipeline; the notebook is not executed. Cell numbers
are those of python-xgboost-starter-0-209-public-mcc.ipynb.

  load     — the shared frame holds train_numeric only (Id, 968 numeric columns,
             Response); the author also reads every column of train_date (cells 2, 5).
             The date columns of the frame's parts are read from train_date by Id and
             appended in file order, so the frame carries both files' columns. The
             author's matrix is the date columns first, then the numeric ones (cell 2,
             `pd.concat([dchunk, nchunk], axis=1)`), every value as float32.
  select   — cell 2: the training rows in chunks of 100000, from each a sample of 5 %
             (`DataFrame.sample(frac=0.05)`, unseeded by the author: here seeded with the
             model seed, 01.11 a); cell 3: XGBClassifier(base_score=0.005) with the
             library's other defaults on that sample; cell 4: the columns whose
             feature_importances_ exceed 0.005 (cell 5 reads them back for every row).
  model    — cell 6: XGBClassifier(max_depth=5, base_score=0.005) fitted on three
             StratifiedKFold folds without shuffling; the notebook predicts the test with
             the model of the last fold (cell 9), so that is the model here: fitted on the
             training rows of the third fold, folds one and two.

Not carried over: the out-of-fold scores of the first two folds and the MCC threshold
picked on them (cells 6–7), since the decision is taken at the class share (20.10/5),
as in the accepted dainq1594/kernel1e8a711495 of this competition; the histogram (cell 4)
and the plot (cell 7); the submission file (cell 10). The author submits labels at that
threshold; the adapter returns the scores' ROC AUC and labels at the class share.

Behaviour on today's libraries (20.10/7), the same as the E71 check gives the original:
xgboost 3.4 defaults (100 trees, depth 6, learning rate 0.3, hist trees) and
feature_importances_ as normalised gain; sklearn.cross_validation is
sklearn.model_selection.

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
ROC AUC, predictions are labels at the training part's class share (20.10/5).

Data: the competition's training frame as check-data built it (E65) with the date
columns of train_date.csv.zip joined by Id, cached as <data_dir>/frame.parquet on first load.
"""

import os
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from ces_runner import kaggle
from ces_runner.adapter import RunResult
from kaggle_frame import cli as frame_cli

NAME = "joconnor/python-xgboost-starter-0-209-public-mcc"
COMPETITION = "bosch-production-line-performance"
TASK = "binary"
TARGET = "Response"
METRIC = "roc_auc"
MSS_COLUMNS = ("L1_S24_F1316", "L1_S25_F2877", "L1_S24_F1255")  # 20.10/4
# The XGBoost settings live inside the wrapper; mpfi moves them by name (PPS).
MODEL_PARAMS = ("max_depth",)
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))
CHUNKSIZE = 100000
DATE = re.compile(r"L\d+_S\d+_D\d+")
NUMERIC = re.compile(r"L\d+_S\d+_F\d+")


def author_matrix(X: pd.DataFrame) -> pd.DataFrame:
    """Date columns, then numeric columns, each in file order, as float32 (cell 2)."""
    dates = [c for c in X.columns if DATE.fullmatch(c)]
    numbers = [c for c in X.columns if NUMERIC.fullmatch(c)]
    return X[dates + numbers].astype(np.float32)


class AuthorSelection(BaseEstimator, TransformerMixin):
    """Cells 2–5: importances of a booster fitted on a 5 % sample of each chunk."""

    def __init__(self, random_state: int = 0) -> None:
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y: Any) -> "AuthorSelection":
        matrix = author_matrix(X)
        y = pd.Series(np.asarray(y, dtype=np.float32), index=matrix.index)
        sample = pd.concat([matrix.iloc[i:i + CHUNKSIZE].sample(frac=0.05, random_state=self.random_state)
                            for i in range(0, len(matrix), CHUNKSIZE)])
        clf = XGBClassifier(base_score=0.005, random_state=self.random_state, n_jobs=N_JOBS)
        clf.fit(sample.values, y.loc[sample.index].values)
        self.important_indices_ = np.where(clf.feature_importances_ > 0.005)[0]
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        return author_matrix(X).values[:, self.important_indices_]


class LastFoldXGB(ClassifierMixin, BaseEstimator):
    """Cell 6: the booster of the last of three unshuffled stratified folds (cell 9 predicts with it)."""

    def __init__(self, max_depth: int = 5, random_state: int = 0) -> None:
        self.max_depth = max_depth
        self.random_state = random_state

    def fit(self, X: np.ndarray, y: Any) -> "LastFoldXGB":
        y = np.asarray(y, dtype=np.float32)
        self.classes_ = np.unique(y)
        train, _ = list(StratifiedKFold(n_splits=3).split(X, y))[-1]
        self.model_ = XGBClassifier(max_depth=self.max_depth, base_score=0.005,
                                    random_state=self.random_state, n_jobs=N_JOBS)
        self.model_.fit(X[train], y[train])
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.model_.predict_proba(X)


def date_columns(ids: pd.Series) -> pd.DataFrame:
    """Every column of train_date for the given Ids, in the order of `ids`."""
    wanted = set(ids)
    path = frame_cli.DATA_DIR / COMPETITION / "data/train_date.csv.zip"
    parts = [chunk[chunk["Id"].isin(wanted)] for chunk in pd.read_csv(path, chunksize=50000)]
    return pd.concat(parts).set_index("Id").reindex(ids.to_numpy())


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    dates = date_columns(frame["Id"])
    frame = pd.concat([frame, pd.DataFrame(dates.to_numpy(), columns=dates.columns, index=frame.index)], axis=1)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    return Pipeline([("select", AuthorSelection()), ("model", LastFoldXGB())])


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
