"""CES adapter: Kaggle kernel juandoso/simple-rf (E70 transfer, order 660).

shelter-animal-outcomes: the outcome of an animal leaving the Austin shelter (five
classes), scored by multiclass log loss. The author's script re-expressed as a
scikit-learn Pipeline; the script is not executed. Line numbers are those of
original/simple-rf.py.

  features — Name dropped (line 20; OutcomeSubtype, also dropped there, is not in the
             competition frame, 12.10/12); DateTime split by strptime with the strict
             format "%Y-%m-%d %H:%M:%S" into Year, Month and ISO weekday, then dropped
             (lines 24–32); the id dropped (lines 35–38); a train/test indicator and
             pd.get_dummies over every remaining column of training and holdout rows
             together, the indicator's dummies dropped (lines 45–53). Like the author's
             concatenation, it is fitted on every row at once: the training part first,
             the holdout after (`first_part` rows).
  model    — RandomForestClassifier(n_estimators=500), fitted on the whole training part
             (lines 70–72); the author sets no random_state, so the model seed takes its
             place (01.11 a); n_jobs is the runner's CES_N_JOBS instead of the author's 2
             (the forest predicts on one thread, `adapter.predict_forests_on_one_thread`).
             Its predict_proba is the submission (lines 72–77), columns in class order.

Not carried over: the listing of ../input (line 12); the validation forest of lines
59–67 (a 250-tree forest on an unseeded 90/10 split whose classification report and
accuracy are only printed, 05.11 p); the submission file (lines 74–77).

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
mlogloss on the forest's probabilities, predictions are the argmax class.

Data: the competition's training frame as check-data built it (E65), cached as
<data_dir>/frame.parquet on first load.
"""

import os
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import log_loss
from sklearn.pipeline import Pipeline

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "juandoso/simple-rf"
COMPETITION = "shelter-animal-outcomes"
TASK = "multiclass"
TARGET = "OutcomeType"
METRIC = "mlogloss"
MSS_COLUMNS = ("DateTime", "Name", "SexuponOutcome")  # 20.10/4
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))


def _convert_date(dt: str) -> tuple[int, int, int]:
    d = datetime.strptime(dt, "%Y-%m-%d %H:%M:%S")
    return d.year, d.month, d.isoweekday()


def _author_frame(part: pd.DataFrame, is_train: int) -> pd.DataFrame:
    df = part.drop(columns=["Name"])
    df["Year"], df["Month"], df["WeekDay"] = zip(*df["DateTime"].map(_convert_date))
    df = df.drop(columns=["DateTime", "AnimalID"])
    df["train"] = is_train
    return df


class AuthorDummies(BaseEstimator, TransformerMixin):
    """Lines 20–53 over every row; the first `first_part` rows are the author's train."""

    def __init__(self, first_part: int = 0) -> None:
        self.first_part = first_part

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorDummies":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        cut = self.first_part or len(X)
        conjunto = pd.concat([_author_frame(X.iloc[:cut], 1), _author_frame(X.iloc[cut:], 0)])
        encoded = pd.get_dummies(conjunto, columns=conjunto.columns)
        return encoded.drop(columns=["train_0", "train_1"], errors="ignore")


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
        ("features", AuthorDummies()),
        ("model", RandomForestClassifier(n_estimators=500, n_jobs=N_JOBS)),
    ])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    train, held = frame.loc[~test], frame.loc[test]
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    if "features" in pipeline.named_steps:
        pipeline.set_params(features__first_part=len(train))
    prepare, model = pipeline[:-1], pipeline.steps[-1][1]
    features = prepare.fit_transform(pd.concat([train, held]).drop(columns=[TARGET]))
    model.fit(features.iloc[:len(train)], train[TARGET].to_numpy())
    probabilities = model.predict_proba(features.iloc[len(train):])
    classes = model.classes_
    metric = log_loss(held[TARGET].to_numpy(), probabilities, labels=classes)
    return RunResult(float(metric), held.index.to_numpy(), classes[np.argmax(probabilities, axis=1)])
