"""CES adapter: Kaggle kernel ashwiniprakash/life-insurance-assesment (E70, 04.11.2026).

prudential-life-insurance-assessment: the risk class of a life insurance applicant. The
notebook's decision tree re-expressed as a scikit-learn Pipeline; the notebook is not
executed. Cell numbers are those of life-insurance-assesment.ipynb.

  impute  — Employment_Info_1, Employment_Info_4, Medical_History_1 and
            Insurance_History_5 filled with their median, Employment_Info_6 with its mean
            (cells 15, 19, 21, 23, 27). The author fills the training table with its own
            statistics and the test table with the test's own (each line does both), so
            this step fits nothing: every table it is given is filled from itself.
  drop    — Medical_History_10, 15, 24, 32 and Family_Hist_2–5 dropped (cells 24–25), and
            the Id (cell 34).
  encode  — Product_Info_2 label encoded, fitted on the training part (cell 32).
  model   — GridSearchCV(DecisionTreeClassifier, max_depth in range(1, 20, 2), 10 folds,
            accuracy) fitted on a train_test_split of the training part with its defaults
            (a quarter set aside, unused by the submitted model) (cells 36, 40); the
            submission is clf_DT.predict on the test table (cell 43). The split and the
            tree are unseeded in the notebook; here both take the run's model seed
            (decision 01.11 (a)).

Not carried over: EDA, shape and missing-value printouts and plots (cells 3–5, 8, 10–14,
16–18, 20, 22, 26, 28, 30–31, 33, 35, 38), the accuracy print on the internal quarter
(cell 40), the random forest grid search, which the author does not submit (cell 41,
"For now i'll use Decison tree for summission", cell 42), and the file write (cell 43).

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
quadratic weighted kappa (the competition's), predictions are the classes.
"""

import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.metrics import cohen_kappa_score
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "ashwiniprakash/life-insurance-assesment"
COMPETITION = "prudential-life-insurance-assessment"
TASK = "ordinal"
TARGET = "Response"
METRIC = "quadratic_kappa"
MSS_COLUMNS = ("BMI", "Wt", "Medical_History_15")  # 20.10/4
# The tree sits inside the grid search built in fit, out of mpfi's reach.
MODEL_PARAMS = ("cv",)
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))

MEDIAN = ("Employment_Info_1", "Employment_Info_4", "Medical_History_1", "Insurance_History_5")
MEAN = ("Employment_Info_6",)
DROPPED = ("Medical_History_10", "Medical_History_15", "Medical_History_24", "Medical_History_32",
           "Family_Hist_3", "Family_Hist_5", "Family_Hist_2", "Family_Hist_4")


class OwnStatisticsFill(BaseEstimator, TransformerMixin):
    """Cells 15–27: gaps filled from the table at hand, as the author fills train and test apart."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "OwnStatisticsFill":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        for column in MEDIAN:
            X[column] = X[column].fillna(X[column].median())
        for column in MEAN:
            X[column] = X[column].fillna(X[column].mean())
        return X.drop(columns=[*DROPPED, "Id"], errors="ignore")


class ProductEncoder(BaseEstimator, TransformerMixin):
    """Cell 32: LabelEncoder of Product_Info_2 fitted on the training table."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "ProductEncoder":
        self.encoder_ = LabelEncoder().fit(X["Product_Info_2"])
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        X["Product_Info_2"] = self.encoder_.transform(X["Product_Info_2"])
        return X


class SplitGridTree(ClassifierMixin, BaseEstimator):
    """Cells 36 and 40: the grid search over tree depth on three quarters of the training rows."""

    def __init__(self, cv: int = 10, random_state: int = 0) -> None:
        self.cv = cv
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y: Any) -> "SplitGridTree":
        X_fit, _, y_fit, _ = train_test_split(X, y, random_state=self.random_state)
        self.search_ = GridSearchCV(DecisionTreeClassifier(random_state=self.random_state),
                                    {"max_depth": range(1, 20, 2)}, cv=self.cv,
                                    scoring="accuracy", n_jobs=N_JOBS).fit(X_fit, y_fit)
        self.classes_ = self.search_.classes_
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.search_.predict(X)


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
        ("impute", OwnStatisticsFill()),
        ("encode", ProductEncoder()),
        ("model", SplitGridTree()),
    ])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    features = frame.drop(columns=[TARGET])
    pipeline.fit(features.loc[~test], frame.loc[~test, TARGET])
    predicted = pipeline.predict(features.loc[test])
    metric = cohen_kappa_score(frame.loc[test, TARGET], predicted, weights="quadratic")
    return RunResult(float(metric), frame.index[test].to_numpy(), predicted)
