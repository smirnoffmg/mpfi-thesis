"""CES adapter: Kaggle kernel omarelgabry/bnp-correlation-predictions (E70, 01.11.2026).

bnp-paribas-cardif-claims-management: whether a claim can be accelerated. The
notebook's submitted model re-expressed as a scikit-learn Pipeline; the notebook is not
executed. Cell numbers are those of bnp-correlation-predictions.ipynb.

  prepare — gaps in float columns take the column mean, gaps in text columns its most
            frequent value, each part from its own rows: the training part from the
            training part, the holdout from the holdout (cell 4 fills train and test
            apart); text columns then label coded by a LabelEncoder fitted on the
            values of both parts together (cell 5); ID dropped (cell 6). Like the
            author's code it is fitted on every row at once: the training part first,
            the holdout after (`first_part` rows).
  model   — xgboost (binary:logistic, every other setting the library's default),
            20 rounds of xgb.train (cell 9); its probabilities are the submission
            (cell 12).

Not carried over: the logistic regression of cell 7 — cell 9 overwrites its
predictions, it serves only the coefficient table and plot of cells 10–11; the
commented-out random forest (cell 8); data preview, info and the target countplot
(cells 1–3); the submission file (cell 12).

The author sets no xgboost seed (0 by default); here the run's model seed. Without row
or column sampling the seed changes nothing, so the model is deterministic in the seed.
Behaviour on today's libraries (20.10/7), the same as the E71 check gives the original:
text columns are object columns, as pandas read them in 2016; the author's chained
assignment `df[f][mask] = value` filled the frame in his pandas and is written here as
a direct assignment (under pandas 3 copy-on-write it would fill nothing); xgboost's
default tree method is now hist.

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
ROC AUC, predictions are labels at the training part's class share (20.10/5).
"""

import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn import preprocessing
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "omarelgabry/bnp-correlation-predictions"
COMPETITION = "bnp-paribas-cardif-claims-management"
TASK = "binary"
TARGET = "target"
METRIC = "roc_auc"
MSS_COLUMNS = ("v22", "v50", "v56")  # 20.10/4
# The XGBoost settings live inside the wrapper; mpfi moves them by name (PPS).
MODEL_PARAMS = ("max_depth", "min_child_weight")
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))
ROUNDS = 20


def _is_text(column: pd.Series) -> bool:
    return column.dtype == object or pd.api.types.is_string_dtype(column)


def _fill(part: pd.DataFrame) -> pd.DataFrame:
    part = part.copy()
    for f in part.columns:
        if part[f].dtype == 'float64':
            part[f] = part[f].fillna(part[f].mean())
        elif _is_text(part[f]):
            part[f] = part[f].astype(object)
            part[f] = part[f].fillna(part[f].value_counts().index[0])
    return part


class AuthorPrepare(BaseEstimator, TransformerMixin):
    """Cells 4–6 over every row; gaps are filled within each part, as the author does."""

    def __init__(self, first_part: int = 0) -> None:
        self.first_part = first_part

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorPrepare":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        cut = self.first_part or len(X)
        parts = [X.iloc[:cut], X.iloc[cut:]] if cut < len(X) else [X]
        df = pd.concat([_fill(part) for part in parts])
        for f in df.columns:
            if df[f].dtype == object:
                lbl = preprocessing.LabelEncoder()
                lbl.fit(np.unique(list(df[f].values)))
                df[f] = lbl.transform(list(df[f].values))
        return df.drop(columns=['ID'], errors='ignore')


class XGBTrain(ClassifierMixin, BaseEstimator):
    # max_depth and min_child_weight are the library's defaults, which the author leaves unset.
    def __init__(self, random_state: int = 0, max_depth: int = 6,
                 min_child_weight: float = 1.0) -> None:
        self.random_state = random_state
        self.max_depth = max_depth
        self.min_child_weight = min_child_weight

    def fit(self, X: pd.DataFrame, y: Any) -> "XGBTrain":
        self.classes_ = np.unique(y)
        params = {"objective": "binary:logistic", "max_depth": self.max_depth,
                  "min_child_weight": self.min_child_weight, "seed": self.random_state,
                  "nthread": N_JOBS}
        self.booster_ = xgb.train(params, xgb.DMatrix(X, np.asarray(y)), ROUNDS)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        positive = self.booster_.predict(xgb.DMatrix(X))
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
    return Pipeline([("prepare", AuthorPrepare()), ("model", XGBTrain())])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    train, held = frame.loc[~test], frame.loc[test]
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    if "prepare" in pipeline.named_steps:
        pipeline.set_params(prepare__first_part=len(train))
    prepare, model = pipeline[:-1], pipeline.steps[-1][1]
    features = prepare.fit_transform(pd.concat([train, held]).drop(columns=[TARGET]))
    model.fit(features.iloc[:len(train)], train[TARGET].to_numpy())
    probabilities = model.predict_proba(features.iloc[len(train):])[:, 1]
    metric = roc_auc_score(held[TARGET], probabilities)
    labels = kaggle.labels_at_share(probabilities, float(train[TARGET].mean()))
    return RunResult(float(metric), held.index.to_numpy(), labels)
