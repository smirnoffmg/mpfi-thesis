"""CES adapter: Kaggle kernel phylliswanjikugitu/streamlining-life-insurance-applications (E70).

prudential-life-insurance-assessment: the risk class of a life insurance applicant. The
notebook compares a network, a logistic regression, a random forest and two XGBoost
models and submits one, the XGBoost on the features chosen by recursive elimination
(cells 80, 89–92); that model is carried over. Cell numbers are those of the .ipynb; the
notebook is not executed.

  fill    — gaps filled with the column means of whatever rows the step is given
            (cells 16–17): the author fills the training table with its own means and
            the test table with the test's own means, and so does this step, fitting
            nothing.
  encode  — Product_Info_2 to LabelEncoder codes fitted on the training rows, the same
            value→code mapping applied to the test rows by `replace` (cells 20–22).
  count   — Medical_Keywords_Count, the row sum of the Medical_Keyword_ columns
            (cells 35, 38–39).
  model   — Response − 1 (cell 48); a 75/25 split of the training rows with the author's
            fixed random_state 1 (cell 49), only its 75 % used for fitting; RFE with
            the default settings (half the features, one dropped per step) around
            XGBClassifier(lr 0.038, max_depth 12, 130 trees, multi:softmax, 8 classes)
            (cells 72, 78); then XGBClassifier(lr 0.35, max_depth 8, 32 trees,
            multi:softmax, 8 classes) on the selected columns (cell 80), whose
            predictions + 1 are the submission (cells 89–90). Both boosters get the
            run's model seed in place of the author's random_state 1; with no row or
            column sampling the seed changes nothing (E71: seeds 0, 1, 2 agree).

Not carried over: the null-share report and the unused drop list (cells 8–14), EDA and
plots (cells 19, 24–36, 41–42, 82–86), the network and its tuner (cells 56–66), the
logistic regression and the random forest, compared but not submitted (cells 69, 75),
the first XGBoost's own score (cell 72 fits it; RFE refits clones), the hand-typed
`sel_features` list (cell 79: printed, never used), the single-row check (cell 88) and
the pickle (cell 94). The Optuna searches (cells 68, 71, 74) are commented out; their
results are typed into cells 72 and 80.

Behaviour on today's libraries (20.10/7): pandas 3 leaves Product_Info_2 an object column
after `replace` of strings by codes, which xgboost refuses; `map` gives the int64 column
the author's pandas 2.x produced by downcasting (E71 patch `.infer_objects()`).

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
quadratic weighted kappa (the competition's), predictions are the classes.
"""

import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.feature_selection import RFE
from sklearn.metrics import cohen_kappa_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBClassifier

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "phylliswanjikugitu/streamlining-life-insurance-applications"
COMPETITION = "prudential-life-insurance-assessment"
TASK = "ordinal"
TARGET = "Response"
METRIC = "quadratic_kappa"
MSS_COLUMNS = ("BMI", "Wt", "Medical_History_15")  # 20.10/4
# The boosters are built in fit, out of mpfi's reach; these move the submitted one.
MODEL_PARAMS = ("max_depth", "n_estimators")
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))


class OwnMeanFill(BaseEstimator, TransformerMixin):
    """Cells 16–17: each table's gaps take that table's own column means."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "OwnMeanFill":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        null_columns = X[X.columns[X.isnull().any()]]
        return X.fillna(null_columns.mean())


class ProductCodes(BaseEstimator, TransformerMixin):
    """Cells 20–22: LabelEncoder codes of Product_Info_2 from the training rows."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "ProductCodes":
        encoder = LabelEncoder().fit(X["Product_Info_2"])
        self.mapping_ = dict(zip(encoder.classes_, encoder.transform(encoder.classes_)))
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = X.copy()
        out["Product_Info_2"] = out["Product_Info_2"].map(self.mapping_)
        return out


class KeywordCount(BaseEstimator, TransformerMixin):
    """Cells 35, 38–39."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "KeywordCount":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = X.copy()
        medical_keyword = out.filter(like="Medical_Keyword_").columns.tolist()
        out["Medical_Keywords_Count"] = out[medical_keyword].sum(axis=1)
        return out


class SelectedXGB(ClassifierMixin, BaseEstimator):
    """Cells 49, 72, 78, 80: RFE around one XGBoost, a second XGBoost on what it keeps."""

    def __init__(self, max_depth: int = 8, n_estimators: int = 32, random_state: int = 1) -> None:
        self.max_depth = max_depth
        self.n_estimators = n_estimators
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y: Any) -> "SelectedXGB":
        y = pd.Series(np.asarray(y), index=X.index)
        self.classes_ = np.unique(y)
        X_train, _, y_train, _ = train_test_split(X, y, test_size=0.25, random_state=1)
        xgb_model = XGBClassifier(learning_rate=0.038, max_depth=12, n_estimators=130,
                                  objective="multi:softmax", num_class=8,
                                  random_state=self.random_state, n_jobs=N_JOBS)
        rfe = RFE(estimator=xgb_model)
        rfe.fit(X_train, y_train)
        self.columns_ = X_train.columns[rfe.support_]
        self.model_ = XGBClassifier(learning_rate=0.35, max_depth=self.max_depth,
                                    n_estimators=self.n_estimators, objective="multi:softmax",
                                    num_class=8, random_state=self.random_state, n_jobs=N_JOBS)
        self.model_.fit(X_train[self.columns_], y_train)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.model_.predict(X[self.columns_])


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
        ("fill", OwnMeanFill()),
        ("encode", ProductCodes()),
        ("count", KeywordCount()),
        ("model", SelectedXGB()),
    ])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    features = frame.drop(columns=["Id", TARGET])
    pipeline.fit(features.loc[~test], frame.loc[~test, TARGET] - 1)
    predicted = pipeline.predict(features.loc[test]) + 1
    metric = cohen_kappa_score(frame.loc[test, TARGET], predicted, weights="quadratic")
    return RunResult(float(metric), frame.index[test].to_numpy(), predicted)
