"""CES adapter: Kaggle kernel altersystem/my-classification (E70, 31.10.2026).

prudential-life-insurance-assessment: the risk class of a life insurance applicant. The
notebook writes one submission, the nine-neighbour KNN (cells 51, 54, 56); that model is
carried over. Cell numbers are those of my-classification.ipynb; the notebook is not
executed.

  impute  — gaps over training and test rows together, as the author concatenates them
            (cells 22–23): Medical_History_1, 10, 15, 24, 32 with 0 (cell 28);
            Family_Hist_2–5 with the mean of Family_Hist_3, read anew before each fill
            (cell 30 — the author's slip, kept); Employment_Info_1, 4, 6 and
            Insurance_History_5 with their own means (cells 32, 34). Id is dropped
            (cell 22).
  dummies — pd.get_dummies of the 60 nominal columns of cell 37, over the same rows.
  reduce  — drops every column whose most frequent value covers more than 95 % of the
            training rows (overfit_reducer, cell 41; fitted on the training rows, as
            the author fits it on X).
  model   — KNeighborsClassifier(n_neighbors=9) (cell 51), fitted, as the author does, on
            the 70 % of the training rows that train_test_split(test_size=.3,
            random_state=777) keeps (cell 45); the subsample is the only random step,
            so the run's model seed is its random_state (the author's seed is 777).

Like the author's concatenation, impute and dummies are fitted on every row at once:
the training part first, the holdout after; reduce and model see the training part.

Not carried over: EDA and plots (cells 2–19, 26–27, 29, 31, 33, 35, 38, 40, 42), the
50-neighbour KNN and the grid search that chose nine (cells 46–50; the author keeps
n_neighbors=9 by hand), the validation scores on the author's 30 % (cells 48–49,
52–53), the submission file (cells 54–56) and the logistic regression grid search
(cells 58–65), which writes no submission.

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
quadratic weighted kappa (the competition's), predictions are the classes.
"""

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.metrics import cohen_kappa_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "altersystem/my-classification"
COMPETITION = "prudential-life-insurance-assessment"
TASK = "ordinal"
TARGET = "Response"
METRIC = "quadratic_kappa"
MSS_COLUMNS = ("BMI", "Wt", "Medical_History_15")  # 20.10/4
# The KNN lives inside the subsampling wrapper; mpfi moves its setting by name (PPS).
MODEL_PARAMS = ("n_neighbors",)
SPLIT_SEED = kaggle.SPLIT_SEED

ZERO_FILL = ["Medical_History_1", "Medical_History_10", "Medical_History_15",
             "Medical_History_24", "Medical_History_32"]
FAMILY = ["Family_Hist_2", "Family_Hist_3", "Family_Hist_4", "Family_Hist_5"]
OWN_MEAN = ["Employment_Info_1", "Employment_Info_4", "Employment_Info_6", "Insurance_History_5"]
CATEGORICAL = ['Product_Info_1', 'Product_Info_2', 'Product_Info_3', 'Product_Info_5', 'Product_Info_6',
               'Product_Info_7', 'Employment_Info_2', 'Employment_Info_3', 'Employment_Info_5',
               'InsuredInfo_1', 'InsuredInfo_2', 'InsuredInfo_3', 'InsuredInfo_4', 'InsuredInfo_5',
               'InsuredInfo_6', 'InsuredInfo_7', 'Insurance_History_1', 'Insurance_History_2',
               'Insurance_History_3', 'Insurance_History_4', 'Insurance_History_7', 'Insurance_History_8',
               'Insurance_History_9', 'Family_Hist_1', 'Medical_History_2', 'Medical_History_3',
               'Medical_History_4', 'Medical_History_5', 'Medical_History_6', 'Medical_History_7',
               'Medical_History_8', 'Medical_History_9', 'Medical_History_11', 'Medical_History_12',
               'Medical_History_13', 'Medical_History_14', 'Medical_History_16', 'Medical_History_17',
               'Medical_History_18', 'Medical_History_19', 'Medical_History_20', 'Medical_History_21',
               'Medical_History_22', 'Medical_History_23', 'Medical_History_25', 'Medical_History_26',
               'Medical_History_27', 'Medical_History_28', 'Medical_History_29', 'Medical_History_30',
               'Medical_History_31', 'Medical_History_33', 'Medical_History_34', 'Medical_History_35',
               'Medical_History_36', 'Medical_History_37', 'Medical_History_38', 'Medical_History_39',
               'Medical_History_40', 'Medical_History_41']


class AuthorImpute(BaseEstimator, TransformerMixin):
    """Cells 22, 28, 30, 32, 34 over the rows it is given."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorImpute":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.drop(columns=["Id"], errors="ignore").copy()
        for column in ZERO_FILL:
            df[column] = df[column].fillna(0)
        for column in FAMILY:
            df[column] = df[column].fillna(df["Family_Hist_3"].mean())
        for column in OWN_MEAN:
            df[column] = df[column].fillna(df[column].mean())
        return df


class Dummies(BaseEstimator, TransformerMixin):
    """Cell 37: one-hot of the nominal columns of whatever rows it is given."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "Dummies":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        present = [c for c in CATEGORICAL if c in X.columns]
        return pd.get_dummies(X, columns=present).reset_index(drop=True)


class OverfitReducer(BaseEstimator, TransformerMixin):
    """Cell 41: columns whose most frequent value exceeds 95 % of the fitted rows go."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "OverfitReducer":
        self.drop_ = [c for c in X.columns
                      if X[c].value_counts().iloc[0] / len(X) * 100 > 95.0]
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return X.drop(columns=self.drop_)


class SubsampledKNN(ClassifierMixin, BaseEstimator):
    """Cells 45 and 51: the KNN fitted on the 70 % that the author's split keeps."""

    def __init__(self, n_neighbors: int = 9, test_size: float = 0.3, random_state: int = 777) -> None:
        self.n_neighbors = n_neighbors
        self.test_size = test_size
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y: Any) -> "SubsampledKNN":
        X_fit, _, y_fit, _ = train_test_split(X, y, test_size=self.test_size,
                                              random_state=self.random_state)
        self.model_ = KNeighborsClassifier(n_neighbors=self.n_neighbors).fit(X_fit, y_fit)
        self.classes_ = self.model_.classes_
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return self.model_.predict_proba(X)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.model_.predict(X)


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
        ("impute", AuthorImpute()),
        ("dummies", Dummies()),
        ("reduce", OverfitReducer()),
        ("model", SubsampledKNN()),
    ])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    train, held = frame.loc[~test], frame.loc[test]
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    names = [name for name, _ in pipeline.steps]
    cut = names.index("reduce") if "reduce" in names else len(names) - 1
    joint, fitted = pipeline[:cut], pipeline[cut:]
    features = joint.fit_transform(pd.concat([train, held]).drop(columns=[TARGET]))
    fitted.fit(features.iloc[:len(train)], train[TARGET].reset_index(drop=True))
    predicted = fitted.predict(features.iloc[len(train):])
    metric = cohen_kappa_score(held[TARGET], predicted, weights="quadratic")
    return RunResult(float(metric), held.index.to_numpy(), predicted)
