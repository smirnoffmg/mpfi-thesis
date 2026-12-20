"""CES adapter: Kaggle kernel abdullahw72/prudential-life-insurance-random-forest (E70, 01.11.2026).

prudential-life-insurance-assessment: the risk class of a life insurance applicant. The
notebook's only model, a random forest, re-expressed as a scikit-learn Pipeline; the
notebook is not executed. Cell numbers are those of the .ipynb.

  prepare — the author's cleaning, done on whatever rows it is given, fitting nothing:
            the author prepares the training table (cell 3) and the test table (cell 4)
            apart, each with its own statistics, and so does this step. Twelve columns
            get the mean of their own table (Employment_Info_4, Insurance_History_5,
            Employment_Info_6, Family_Hist_2–5, Medical_History_1, 10, 15, 24, 32);
            Product_Info_2 is label encoded by a LabelEncoder fitted on the same table
            (cell 3 for train, refitted in cell 4 for test); columns still holding a gap
            are dropped (dropna(axis=1), which removes Employment_Info_1 in both parts of
            the shared split); InsuredInfo_7 is dropped (cells 4 and 15). Id and Response
            are left out before the pipeline (cells 5 and 15).
  model   — RandomForestClassifier(5000 trees, min_samples_leaf 100, gini,
            random_state 1) fitted on all training rows (cells 10, 12); predictions are
            its classes (cell 16). The author's seed 1 is the model seed here.

Not carried over: info printing (cell 2), the two VarianceThreshold(0.07) fits (cells
7–8, 13–14), whose support the author only looks at and never applies, the commented
split (cell 11), reading the test file again for its Id and writing F_check.csv (cells
17–19). If a column of the cleaning list is missing (a dropped MSS column), the step
fails, as the author's cell 3 would.

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
quadratic weighted kappa (the competition's), predictions are the classes.
"""

import os
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import cohen_kappa_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "abdullahw72/prudential-life-insurance-random-forest"
COMPETITION = "prudential-life-insurance-assessment"
TASK = "ordinal"
TARGET = "Response"
METRIC = "quadratic_kappa"
MSS_COLUMNS = ("BMI", "Wt", "Medical_History_15")  # 20.10/4
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))

MEAN_FILLED = ("Employment_Info_4", "Insurance_History_5", "Employment_Info_6", "Family_Hist_2",
               "Family_Hist_3", "Family_Hist_4", "Family_Hist_5", "Medical_History_1",
               "Medical_History_10", "Medical_History_15", "Medical_History_24",
               "Medical_History_32")


class AuthorPrepare(BaseEstimator, TransformerMixin):
    """Cells 3–4 and 15: mean fill, label code and gap-column drop within the table given."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorPrepare":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        for column in MEAN_FILLED:
            X[column] = X[column].fillna(X[column].mean())
        X["Product_Info_2"] = LabelEncoder().fit_transform(X["Product_Info_2"])
        X = X.dropna(axis=1)
        return X.drop(columns=["InsuredInfo_7"])


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    return Pipeline([
        ("prepare", AuthorPrepare()),
        ("model", RandomForestClassifier(n_estimators=5000, min_samples_leaf=100, criterion="gini",
                                         oob_score=False, random_state=1, n_jobs=N_JOBS)),
    ])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    features = frame.drop(columns=["Id", TARGET])
    pipeline.fit(features.loc[~test], frame.loc[~test, TARGET])
    predicted = pipeline.predict(features.loc[test])
    metric = cohen_kappa_score(frame.loc[test, TARGET], predicted, weights="quadratic")
    return RunResult(float(metric), frame.index[test].to_numpy(), predicted)
