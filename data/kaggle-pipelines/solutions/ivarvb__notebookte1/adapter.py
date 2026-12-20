"""CES adapter: Kaggle kernel ivarvb/notebookte1 (E70).

shelter-animal-outcomes: the outcome of an animal leaving the Austin shelter (five
classes). The notebook's random forest re-expressed as a scikit-learn Pipeline; the
notebook is not executed. The notebook has one code cell (cell 0); line numbers are
those of its source.

  encode — `transformX` (lines 18–25, called on lines 55–56): AnimalType, Breed and Color
           (`atrsel`, line 45) each label encoded by a fresh LabelEncoder fitted on the
           table it is given. The author calls it on train and on test apart, so the test
           gets codes of its own values and a code means different breeds and colours in
           the two parts — kept (02.11 e): the encoder is refitted on every table it
           transforms.
  model  — RandomForestClassifier(n_estimators=100, random_state=0) (lines 83–84), fitted
           on 90 % of the encoded training rows: `train_test_split(test_size=0.10,
           random_state=42)` (lines 60–61), the author's fixed split, stays fixed; the
           other 10 % only feed the printed validation accuracy (lines 85–87).
           predict_proba on the test is the submission (lines 90–91).

The author's `df_train['OutcomeType'].replace([...], [0, 1, 2, 3, 4], inplace=True)`
(lines 49–50) is a no-op under pandas 3 Copy-on-Write, so the labels stay strings; their
sorted order is the author's 0–4 order and the column order of the submission, so the
forest and its probabilities are the same either way.

Not carried over: NaN counts and prints (lines 35–36, 68–74), the validation accuracy
(lines 85–87, nothing from it reaches the submission), the submission file (lines 91–94).

Forest fitted on CES_N_JOBS threads (each tree's seed is drawn before the fit, so the
trees do not depend on threads), predicting with one thread, as the author does: the sum
of the trees' probabilities on threads changes in the last bit between runs.

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
multiclass log loss (the competition's), predictions are the argmax class. None of the
three MSS columns is a feature here (the author keeps AnimalType, Breed and Color), so
MSS leaves the model untouched. Because the holdout is encoded on its own, its accuracy
(0.364 at seed 0) falls below the author's printed validation accuracy (0.430 on the
training part) and below the majority class (0.403).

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
from sklearn.metrics import log_loss
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "ivarvb/notebookte1"
COMPETITION = "shelter-animal-outcomes"
TASK = "multiclass"
TARGET = "OutcomeType"
METRIC = "mlogloss"
MSS_COLUMNS = ("DateTime", "Name", "SexuponOutcome")  # 20.10/4; none is a feature of the model
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))
ATRSEL = ["AnimalType", "Breed", "Color"]


class AuthorEncode(BaseEstimator, TransformerMixin):
    """`transformX`: each column label encoded on the very table being transformed."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorEncode":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = X[ATRSEL].copy()
        for column in ATRSEL:
            out[column] = LabelEncoder().fit_transform(out[column])
        return out


class SplitForest(ClassifierMixin, BaseEstimator):
    """Lines 51–52 and 79–80: the forest on the 90 % of rows the author's split keeps."""

    def __init__(self, n_estimators: int = 100, test_size: float = 0.10,
                 split_seed: int = 42, random_state: int = 0) -> None:
        self.n_estimators = n_estimators
        self.test_size = test_size
        self.split_seed = split_seed
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y: Any) -> "SplitForest":
        X_train, _, y_train, _ = train_test_split(
            X, y, test_size=self.test_size, random_state=self.split_seed
        )
        self.forest_ = RandomForestClassifier(
            n_estimators=self.n_estimators, random_state=self.random_state, n_jobs=N_JOBS
        ).fit(X_train, y_train)
        self.forest_.set_params(n_jobs=1)
        self.classes_ = self.forest_.classes_
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return self.forest_.predict_proba(X)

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
    return Pipeline([("encode", AuthorEncode()), ("model", SplitForest())])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    features = frame.drop(columns=[TARGET])
    pipeline.fit(features.loc[~test], frame.loc[~test, TARGET])
    probabilities = pipeline.predict_proba(features.loc[test])
    classes = pipeline.classes_
    metric = log_loss(frame.loc[test, TARGET], probabilities, labels=classes)
    return RunResult(
        float(metric), frame.index[test].to_numpy(), classes[probabilities.argmax(axis=1)]
    )
