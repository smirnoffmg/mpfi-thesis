"""CES adapter: Kaggle kernel arsenyinfo/easy-feature-selection-pipeline-0-55-at-lb (E70, 26.10.2026).

mercedes-benz-greener-manufacturing: the time a car spends on the test bench. The
author's script already fits one make_pipeline(DictVectorizer, SFS, LinearRegression)
(l. 25–36); here the same steps, with the table preparation before them made steps
too. The script itself is not executed. Line numbers are those of
easy-feature-selection-pipeline-0-55-at-lb.py.

  constants — ID left out (l. 13–15) and every column with a single value on the
              training rows dropped from both tables (l. 17–20).
  records   — each row as a mapping of column to value (l. 22–23).
  dv        — DictVectorizer: the categorical columns one-hot, the binary ones as they
              are, vocabulary of the training rows (l. 25).
  sfs       — mlxtend SequentialFeatureSelector(LinearRegression): forward, not
              floating, 50 features by R² over 3 unshuffled folds (l. 26–32).
  model     — LinearRegression on the 50 selected features (l. 34).

Nothing in it is random: the folds are unshuffled and the author sets no seed, so a
change of model seed changes no prediction. Not carried over: SFS progress printing
(verbose 2) and the submission file (l. 36–38). mlxtend is 0.25.0, scikit-learn 1.9.1
(20.10/7); the author's versions of 2017 are not recorded.

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric R²
(the competition's), predictions are times.
"""

import os
from pathlib import Path
from typing import Any

import pandas as pd
from mlxtend.feature_selection import SequentialFeatureSelector as SFS
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "arsenyinfo/easy-feature-selection-pipeline-0-55-at-lb"
COMPETITION = "mercedes-benz-greener-manufacturing"
TASK = "regression"
TARGET = "y"
METRIC = "r2"
MSS_COLUMNS = ("X0", "X127", "X314")  # 20.10/4
SPLIT_SEED = kaggle.SPLIT_SEED
ID = "ID"

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))


class DropConstants(BaseEstimator, TransformerMixin):
    def fit(self, X: pd.DataFrame, y: Any = None) -> "DropConstants":
        features = X.drop(columns=[ID], errors="ignore")
        self.keep_ = [k for k in features.columns if len(features[k].unique()) != 1]
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return X[self.keep_]


def as_records(X: pd.DataFrame) -> list[dict[str, Any]]:
    return [dict(row) for _, row in X.iterrows()]


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    sfs = SFS(LinearRegression(), k_features=50, forward=True, floating=False,
              scoring='r2', cv=3, n_jobs=N_JOBS)
    return Pipeline([
        ("constants", DropConstants()),
        ("records", FunctionTransformer(as_records)),
        ("dv", DictVectorizer()),
        ("sfs", sfs),
        ("model", LinearRegression()),
    ])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    train, held = frame.loc[~test], frame.loc[test]
    pipeline.fit(train.drop(columns=[TARGET]), train[TARGET])
    predicted = pipeline.predict(held.drop(columns=[TARGET]))
    return RunResult(float(r2_score(held[TARGET], predicted)), held.index.to_numpy(), predicted)
