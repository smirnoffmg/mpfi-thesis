"""CES adapter: Kaggle kernel shoichisawada/svm-randomforest-and-dnn (E70, 20.10.2026).

prudential-life-insurance-assessment: the risk class of a life insurance applicant. The
notebook trains a linear SVM, a random forest and a network and writes a submission for
the forest (cell 13) and one for the network (cell 17) without naming either as chosen;
the forest is carried over, the last submission built on the libraries the protocol
admits (21.10/1). Cell numbers are those of the .ipynb;
the notebook is not executed.

  dummies — pd.get_dummies of the features, the Id and the target left out (cells 1–2);
            the author encodes training and test rows apart (cell 5), and so does this
            step, fitting nothing.
  scale   — StandardScaler (cell 3).
  impute  — SimpleImputer(mean) after the scaling (cell 4).
  model   — RandomForestClassifier(100 trees, gini, max_depth 25) (cell 11); the author
            sets no seed, so his own runs differ; here the run's model seed is given.

Not carried over: the grid searches (cells 7, 10), whose results the author does not
use, the SVM (cells 8–9), the pickles and the network (cells 14–17).

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
quadratic weighted kappa (the competition's), predictions are the classes.
"""

import os
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import cohen_kappa_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "shoichisawada/svm-randomforest-and-dnn"
COMPETITION = "prudential-life-insurance-assessment"
TASK = "ordinal"
TARGET = "Response"
METRIC = "quadratic_kappa"
MSS_COLUMNS = ("BMI", "Wt", "Medical_History_15")  # 20.10/4
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))


class Dummies(BaseEstimator, TransformerMixin):
    """Cells 2 and 5: one-hot of whatever rows it is given, as the author does per table."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "Dummies":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return pd.get_dummies(X)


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
        ("dummies", Dummies()),
        ("scale", StandardScaler().set_output(transform="pandas")),
        ("impute", SimpleImputer(strategy="mean").set_output(transform="pandas")),
        ("model", RandomForestClassifier(n_estimators=100, criterion="gini", max_depth=25,
                                         random_state=0, n_jobs=N_JOBS)),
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
