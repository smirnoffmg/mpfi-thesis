"""CES adapter: Kaggle kernel blueberry90/notebooka5681cbc1a (E70, 03.11.2026).

springleaf-marketing-response: whether a customer responds to a mailing. The notebook's
submitted model (an XGBoost classifier on the 250 columns a forest ranked highest)
re-expressed as a scikit-learn Pipeline; the notebook is not executed. Cell numbers are
those of the .ipynb, markdown cells counted.

  drop     — the 94 "mixed" columns typed in cell 11 (cells 12–13, 15–16) and the 11
             columns typed in cell 20 as more than half empty (cells 20–21). Both lists
             are the author's, typed by hand from the dtypes and null shares of the full
             Kaggle train (cells 10, 18–19); kept as typed.
  convert  — cell 28, applied to each part on its own as cells 29–30 do: a column whose
             first value is not a number gets gaps as "Void" and LabelEncoder codes fitted
             on that part; any other column gets gaps as 0. The holdout is therefore
             encoded on its own, as the author's test is (kept).
  model    — cells 34–44, 57–60, 63, 70: all positive rows of the training part and
             38000 negative rows drawn at random (cell 38, unseeded: here seeded with the
             model seed, decision 01.11/a); eleven RandomForestClassifier with default
             settings and random_state 0, 50, …, 500 (shifted by the model seed) fitted on
             all columns (the ID included, as `select` of cell 42 keeps it); columns ranked
             by their mean feature importance, the first 250 kept; XGBClassifier with
             default settings fitted on them (cell 70) and its probability of class 1 as
             the score.

Not carried over: EDA and the csv dumps (cells 5–10, 14, 17–19, 22–27, 31–37, 39, 41,
45, 59, 61, 82–84, 88–89), the 70/30 split and every evaluation on it (cells 47, 66–67,
71–74), the logistic regression, KNN and linear SVM (cells 64–67, 75–79), which do not
reach the submission, and the commented-out undersampling and cross-validation (cells
51–54, 70, 79). The forests and XGBoost run on CES_N_JOBS threads; a forest's result does
not depend on it.

Repairs of the author's code, the same in the E71 check of the original (patches.md):
cell 85 predicts on every column of the test while the model knows 250 — it fails on any
data; the test is cut to the 250 chosen columns, the only reading under which the cell
runs. Cell 81 samples 38000 test rows, more than our holdout has (decision 02.11/e); every
holdout row is predicted, and a row's prediction does not depend on which others are
sampled.

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric ROC
AUC, predictions are labels at the training part's class share (20.10/5).

Data: the competition's training frame as check-data built it (E65), cached as
<data_dir>/frame.parquet on first load.
"""

import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBClassifier

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "blueberry90/notebooka5681cbc1a"
COMPETITION = "springleaf-marketing-response"
TASK = "binary"
TARGET = "target"
METRIC = "roc_auc"
MSS_COLUMNS = ("VAR_1082", "VAR_1180", "VAR_1081")  # 20.10/4
# The forest ranking and XGBoost are built in fit, out of reach; mpfi moves these by name.
MODEL_PARAMS = ("n_features", "n_negatives")
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))

MIXED = (8, 9, 10, 11, 12, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 38, 39, 40,
         41, 42, 43, 44, 58, 59, 60, 61, 62, 63, 66, 67, 68, 69, 70, 71, 72, 73, 75, 76, 77, 78, 79,
         80, 83, 84, 114, 156, 157, 158, 159, 166, 167, 168, 169, 176, 177, 178, 179, 188, 189, 190,
         191, 196, 202, 204, 207, 213, 214, 216, 217, 222, 225, 228, 229, 231, 235, 238, 239, 244,
         266, 283, 305, 404, 427, 428, 454, 466, 467, 493, 840)
MOSTLY_EMPTY = ['VAR_0074', 'VAR_0205', 'VAR_0206', 'VAR_0208', 'VAR_0209', 'VAR_0210',
                'VAR_0211', 'VAR_0226', 'VAR_0230', 'VAR_0232', 'VAR_0236']
DROPPED = ['VAR_' + str(n).zfill(4) for n in MIXED] + MOSTLY_EMPTY
FOREST_SEEDS = np.arange(0, 501, 50)


class AuthorDrop(BaseEstimator, TransformerMixin):
    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorDrop":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return X.drop(columns=DROPPED)


def _as_read_csv(column: pd.Series) -> pd.Series:
    """Nullable integers of the cached frame as read_csv gives them: float with NaN gaps."""
    if isinstance(column.dtype, pd.Int64Dtype):
        return column.astype(float) if column.isna().any() else column.astype(np.int64)
    return column


def _conversion(dataframe: pd.DataFrame) -> pd.DataFrame:
    dataframe = dataframe.reset_index(drop=True)
    for col in dataframe:
        dataframe[col] = _as_read_csv(dataframe[col])
        nans = dataframe[col].isnull().sum()
        if not np.isreal(dataframe[col][0]):
            if nans > 0:
                dataframe[col] = dataframe[col].fillna('Void')
            dataframe[col] = dataframe[col].astype(str)
            dataframe[col] = LabelEncoder().fit_transform(dataframe[col])
        else:
            if nans > 0:
                dataframe[col] = dataframe[col].fillna(0)
    return dataframe


class Convert(BaseEstimator, TransformerMixin):
    """Cell 28 on whatever part it is given, fitted on that part alone (cells 29–30)."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "Convert":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return _conversion(X.copy())


class ForestRankedXGB(ClassifierMixin, BaseEstimator):
    """Cells 38–44, 57–60, 63, 70: negatives sampled, columns ranked by forests, XGBoost."""

    def __init__(self, n_negatives: int = 38000, n_features: int = 250,
                 random_state: int = 0) -> None:
        self.n_negatives = n_negatives
        self.n_features = n_features
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y: Any) -> "ForestRankedXGB":
        y = pd.Series(np.asarray(y), index=X.index)
        self.classes_ = np.unique(y)
        no = X[y == 0].sample(n=self.n_negatives, random_state=self.random_state)
        si = X[y == 1]
        X2 = pd.concat([no, si], axis=0)
        y2 = pd.concat([y[no.index], y[si.index]])
        temp = pd.DataFrame({'atributo': list(X2.columns)})
        for seed in FOREST_SEEDS + self.random_state:
            clf = RandomForestClassifier(random_state=int(seed), n_jobs=N_JOBS).fit(X2, y2)
            temp['semilla_' + str(seed)] = clf.feature_importances_
        temp['importancia'] = temp.iloc[:, 1:].apply(np.mean, axis=1)
        ranking = temp[['atributo', 'importancia']].sort_values(
            'importancia', ascending=False).reset_index(drop=True)
        self.columns_ = list(ranking.iloc[:, 0].head(self.n_features))
        self.model_ = XGBClassifier(random_state=self.random_state, n_jobs=N_JOBS)
        self.model_.fit(X2[self.columns_], y2)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return self.model_.predict_proba(X[self.columns_])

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
    return Pipeline([("drop", AuthorDrop()), ("convert", Convert()),
                     ("model", ForestRankedXGB())])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    features = frame.drop(columns=[TARGET])
    pipeline.fit(features.loc[~test], frame.loc[~test, TARGET].to_numpy())
    probabilities = pipeline.predict_proba(features.loc[test])[:, 1]
    metric = roc_auc_score(frame.loc[test, TARGET], probabilities)
    labels = kaggle.labels_at_share(probabilities, float(frame.loc[~test, TARGET].mean()))
    return RunResult(float(metric), frame.index[test].to_numpy(), labels)
