"""CES adapter: Kaggle kernel yashpatel5400/random-forest-with-xgboost (E70, 03.11.2026).

liberty-mutual-group-property-inspection-prediction: the hazard score of a property,
scored by normalized Gini. The script's model re-expressed as a scikit-learn Pipeline;
the script is not executed. Line numbers are those of random-forest-with-xgboost.py.

  encode — every column but Hazard replaced by the position of its value among the
           training rows' unique values in order of appearance (lines 15–21); the
           author's test is mapped with the training mapper. The isinstance(..., int)
           test of line 18 never holds for a column read by pandas (its values are
           numpy integers or strings), so numeric columns are recoded too — kept. Id is
           the author's index (lines 12–13), not a feature.
  model  — RandomForestClassifier(n_estimators=25) on Hazard as classes (lines 27, 29);
           the prediction is predict_proba(test)[:, 1], the probability of the second
           smallest Hazard class (Hazard == 2), as the submission writes it (line 49).

Not carried over: the xgb.train booster (lines 31–42) and test_probs, the average of the
forest and the booster (lines 45–46): neither reaches the submission, which is the
forest's column 1 alone (line 49). The commented-out GradientBoostingClassifier (lines
23–25), the prints and the submission file (lines 48, 50).

The author sets no random_state for the forest; here the run's model seed (decision 01.11
(a)). Today's libraries (20.10/7): max_features of the classifier defaults to "sqrt", which
is what "auto" meant for a classifier in 2015; nothing else changes.

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
normalized Gini (the competition's), predictions are the submitted scores.

Data: the competition's training frame as check-data built it (E65), cached as
<data_dir>/frame.parquet on first load.
"""

import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "yashpatel5400/random-forest-with-xgboost"
COMPETITION = "liberty-mutual-group-property-inspection-prediction"
TASK = "regression"
TARGET = "Hazard"
METRIC = "normalized_gini"
MSS_COLUMNS = ("T1_V2", "T1_V1", "T1_V11")  # 20.10/4
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))


class AppearanceCodes(BaseEstimator, TransformerMixin):
    """Lines 15–21: each column coded by the order its values first appear in training."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AppearanceCodes":
        self.mappers_ = {}
        for column in X.columns.drop("Id", errors="ignore"):
            unique_vals = X[column].unique()
            if not isinstance(unique_vals[0], int):
                self.mappers_[column] = dict(zip(unique_vals, range(len(unique_vals))))
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = X.drop(columns=["Id"], errors="ignore").copy()
        for column, mapper in self.mappers_.items():
            out[column] = out[column].map(mapper).astype(int)
        return out


def _gini(y: np.ndarray, p: np.ndarray) -> float:
    rows = np.asarray(np.c_[y, p, np.arange(len(y))], dtype=float)
    rows = rows[np.lexsort((rows[:, 2], -rows[:, 1]))]
    return float((rows[:, 0].cumsum().sum() / rows[:, 0].sum() - (len(y) + 1) / 2) / len(y))


def normalized_gini(y: np.ndarray, p: np.ndarray) -> float:
    return _gini(y, p) / _gini(y, y)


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
        ("encode", AppearanceCodes()),
        ("model", RandomForestClassifier(n_estimators=25, n_jobs=N_JOBS)),
    ])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    features = frame.drop(columns=[TARGET])
    pipeline.fit(features.loc[~test], frame.loc[~test, TARGET])
    predicted = pipeline.predict_proba(features.loc[test])[:, 1]
    metric = normalized_gini(frame.loc[test, TARGET].to_numpy(), predicted)
    return RunResult(metric, frame.index[test].to_numpy(), predicted)
