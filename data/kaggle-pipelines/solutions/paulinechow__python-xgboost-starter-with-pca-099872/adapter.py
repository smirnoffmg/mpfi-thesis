"""CES adapter: Kaggle kernel paulinechow/python-xgboost-starter-with-pca-099872 (E70, 02.11.2026).

bosch-production-line-performance: whether a part fails quality control. The notebook's
model re-expressed as a scikit-learn Pipeline; the notebook is not executed. Cell
numbers are those of python-xgboost-starter-with-pca-099872.ipynb.

  load     — the shared frame holds train_numeric only; the author also reads every
             column of train_date (cells 2, 11). They depend on the part's own row alone,
             so they are joined to the frame by Id once, read as float32 like the author.
  select   — cells 2–4, 9–11: the matrix is the 1156 date columns, then the 968 numeric
             ones (cell 2 reads numeric columns 0–968, Response left out), float32, gaps
             0. A 5 % sample of each 100 000-row chunk of the training rows, in the
             author's sampled order (cell 2), fits XGBClassifier(base_score=0.005)
             (cell 9); the columns with feature importance above 0.001 are kept (cell 10)
             and read for every row (cell 11, which maps the indices back to the two
             files; here they index the same matrix). The sample is unseeded in the
             notebook; here it takes the model seed (decision 01.11 (a)).
  pca      — PCA with 20 components (cell 12); random_state is the model seed, used
             only if the solver is randomized (01.11 (a)).
  model    — XGBClassifier(base_score=0.005), the library's defaults otherwise (cell 12),
             fitted on every training row.

Not carried over: the explained-variance study and plots (cells 5–7, commented out by the
author, and cell 10's histogram); the 3-fold cross_val_score of PCA(100) + XGBoost on the
sample (cell 8), which only prints scores; the MCC threshold (cell 13) and the
submission (cells 14–16) — the out-of-fold loop that fed cell 13 is commented out, so it
sees preds of ones and picks 0.01; the decision here is taken at the class share
(20.10/5). The version drift of xgboost (defaults, gain importances) and scikit-learn
(sklearn.cross_validation is gone) is not a transfer error (20.10/7).

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
ROC AUC, predictions are labels at the training part's class share (20.10/5).
"""

import os
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from ces_runner import kaggle
from ces_runner.adapter import RunResult
from kaggle_frame import cli as frame_cli

NAME = "paulinechow/python-xgboost-starter-with-pca-099872"
COMPETITION = "bosch-production-line-performance"
TASK = "binary"
TARGET = "Response"
METRIC = "roc_auc"
MSS_COLUMNS = ("L1_S24_F1316", "L1_S25_F2877", "L1_S24_F1255")  # 20.10/4
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))
CHUNKSIZE = 50000
DATE = re.compile(r"L\d+_S\d+_D\d+")
NUMERIC = re.compile(r"L\d+_S\d+_F\d+")


def author_columns(columns: pd.Index) -> list[str]:
    """Date columns, then numeric ones, each in file order (cell 2)."""
    return [c for c in columns if DATE.fullmatch(c)] + [c for c in columns if NUMERIC.fullmatch(c)]


class ImportanceSelection(BaseEstimator, TransformerMixin):
    """Cells 2–4, 9–11: XGBoost on a 5 % sample keeps the columns it finds important."""

    def __init__(self, frac: float = 0.05, chunksize: int = 100000, threshold: float = 0.001,
                 random_state: int = 0) -> None:
        self.frac = frac
        self.chunksize = chunksize
        self.threshold = threshold
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y: Any) -> "ImportanceSelection":
        columns = author_columns(X.columns)
        matrix = X[columns].astype(np.float32).set_index(X['Id'].to_numpy())
        target = pd.Series(np.asarray(y, dtype=np.float32), index=matrix.index).fillna(0)
        sample = pd.concat([
            matrix.iloc[start:start + self.chunksize].sample(frac=self.frac, random_state=self.random_state)
            for start in range(0, len(matrix), self.chunksize)
        ])
        clf = XGBClassifier(base_score=0.005, random_state=self.random_state, n_jobs=N_JOBS)
        clf.fit(sample.fillna(0).values, target.loc[sample.index].values.ravel())
        important_indices = np.where(clf.feature_importances_ > self.threshold)[0]
        self.columns_ = [columns[i] for i in important_indices]
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        return X[self.columns_].astype(np.float32).fillna(0).values


def _dates_for(ids: pd.Series) -> pd.DataFrame:
    wanted = set(ids)
    path = frame_cli.DATA_DIR / COMPETITION / "data/train_date.csv.zip"
    parts = [chunk[chunk.index.isin(wanted)]
             for chunk in pd.read_csv(path, index_col=0, dtype=np.float32, chunksize=CHUNKSIZE)]
    return pd.concat(parts).reindex(ids.to_numpy())


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    dates = _dates_for(frame['Id'])
    frame = pd.concat([frame, dates.reset_index(drop=True)], axis=1)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    return Pipeline([
        ("select", ImportanceSelection()),
        ("pca", PCA(n_components=20)),
        ("xgb", XGBClassifier(base_score=0.005, n_jobs=N_JOBS)),
    ])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    train, held = frame.loc[~test], frame.loc[test]
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    pipeline.fit(train.drop(columns=[TARGET]), train[TARGET].to_numpy())
    probabilities = pipeline.predict_proba(held.drop(columns=[TARGET]))[:, 1]
    metric = roc_auc_score(held[TARGET], probabilities)
    labels = kaggle.labels_at_share(probabilities, float(train[TARGET].mean()))
    return RunResult(float(metric), held.index.to_numpy(), labels)
