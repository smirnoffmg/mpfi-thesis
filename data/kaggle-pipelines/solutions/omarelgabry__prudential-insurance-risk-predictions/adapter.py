"""CES adapter: Kaggle kernel omarelgabry/prudential-insurance-risk-predictions (E70, 03.11.2026).

prudential-life-insurance-assessment: the risk class of a life insurance applicant. The
notebook's only model, an xgboost multi:softmax booster, re-expressed as a scikit-learn
Pipeline; the notebook is not executed. Cell numbers are those of the .ipynb.

  prepare — the author's cleaning, done on whatever rows it is given (cells 5–7):
            text columns (Product_Info_2) label encoded by a LabelEncoder fitted on the
            union of training and test values (cell 5), here the sorted union of the
            training part's values and those of the rows given, which is the author's
            coding while the holdout brings no value the training part lacks (it brings
            none in the shared split); then every float64 column gets the mean of its own
            table and every other column its own table's median (cell 6), training and
            test apart, so the holdout's gaps take the holdout's means as the author's
            test table took its own. Id and Response are left out before the pipeline
            (cell 7).
  model   — XGBClassifier, objective multi:softmax, 8 classes, 20 boosting rounds, every
            other setting the library default (cell 10: xgb.train(params, dtrain, 20));
            fitted on Response − 1 and predicted classes + 1 (cells 8, 11). The author
            sets no seed; nothing in these settings draws at random, so the model seed
            given here changes nothing.

Not carried over: the plots and info printing (cells 3–4), the commented random forest
(cell 9), the submission file (cell 12). The import of sklearn.cross_validation (cell 1)
is never used.

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
quadratic weighted kappa (the competition's), predictions are the classes.
"""

import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.metrics import cohen_kappa_score
from sklearn.pipeline import Pipeline

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "omarelgabry/prudential-insurance-risk-predictions"
COMPETITION = "prudential-life-insurance-assessment"
TASK = "ordinal"
TARGET = "Response"
METRIC = "quadratic_kappa"
MSS_COLUMNS = ("BMI", "Wt", "Medical_History_15")  # 20.10/4
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))


class AuthorPrepare(BaseEstimator, TransformerMixin):
    """Cells 5–6: label codes over training and given values, gaps by the table's own mean or median."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorPrepare":
        self.text_ = [c for c in X.columns if not pd.api.types.is_numeric_dtype(X[c])]
        self.values_ = {c: set(X[c].dropna()) for c in self.text_}
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        for column in self.text_:
            codes = np.array(sorted(self.values_[column] | set(X[column].dropna())))
            X[column] = np.searchsorted(codes, X[column].to_numpy()).astype(np.int64)
        for column in X.columns:
            if X[column].dtype == "float64":
                X[column] = X[column].fillna(X[column].mean())
            else:
                X[column] = X[column].fillna(X[column].median())
        return X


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
        ("model", xgb.XGBClassifier(objective="multi:softmax", n_estimators=20,
                                    random_state=0, n_jobs=N_JOBS)),
    ])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    features = frame.drop(columns=["Id", TARGET])
    pipeline.fit(features.loc[~test], frame.loc[~test, TARGET] - 1)
    predicted = pipeline.predict(features.loc[test]).astype(int) + 1
    metric = cohen_kappa_score(frame.loc[test, TARGET], predicted, weights="quadratic")
    return RunResult(float(metric), frame.index[test].to_numpy(), predicted)
