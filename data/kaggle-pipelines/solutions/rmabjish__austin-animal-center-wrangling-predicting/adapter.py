"""CES adapter: Kaggle kernel rmabjish/austin-animal-center-wrangling-predicting (E70, 01.11.2026).

shelter-animal-outcomes: what became of an animal leaving the Austin shelter (adoption,
death, euthanasia, return to owner, transfer). The notebook's submission model
re-expressed as a scikit-learn Pipeline; the notebook is not executed. Cell numbers are
those of austin-animal-center-wrangling-predicting.ipynb.

  features — the author's code for the training table and for the test table, kept as
             written, so the parts are processed apart (cells 8–31); it is given every
             row at once, the training part first, the holdout after (`first_part` rows).
             Name becomes 1 if given, 0 if a gap (cell 10); AgeuponOutcome becomes weeks
             by age_in_weeks — years × 52, months × 4.5, weeks as they are, any number of
             days 1, a gap 0 (cells 13–14); Breed becomes 1 if it contains "Mix", else 0
             (cells 16–17); day of week, month and year of DateTime (cell 19);
             AnimalType, SexuponOutcome and Color label encoded by encoders fitted on
             each part apart (cells 26–27: the holdout's codes come from the holdout
             itself and need not match the training codes; a gap in the holdout's
             SexuponOutcome is a category of its own) — kept as written. The columns
             are Name, AnimalType, SexuponOutcome, AgeuponOutcome, Breed, Color,
             dayofweek, month, year, in the frame's order (cell 31).
  rows     — the training part loses its rows with a gap left after cells 8–19
             (cell 23: `train.dropna()`, before the encoding of cell 26), done in `run`
             since a Pipeline step cannot drop rows; the holdout keeps every row.
  model    — RandomForestClassifier(n_estimators=1000), the library's other defaults,
             fitted on the whole remaining training part (cell 38 refits cell 35's
             forest on the same rows; the second fit is the submission). The author
             sets no random_state; the run's model seed is set as it (decision 01.11 (a)).

Not carried over: printing the tables, shapes, gaps and counts (cells 1–5, 11, 20, 22,
28, 33, and the bare display lines of cells 30–32, whose target and X are `run`'s); the 80/20 train_test_split of cell 34 (random_state 1), whose parts
nothing uses; the training accuracy of cell 35; the submission file (cell 40).

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
multiclass log loss (the competition's), predictions are the classes of highest
probability. Frame, holdout and MSS columns as enotmu/simple-logistic-or-rf, the other
solution of this competition.
"""

import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import log_loss
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "rmabjish/austin-animal-center-wrangling-predicting"
COMPETITION = "shelter-animal-outcomes"
TASK = "multiclass"
TARGET = "OutcomeType"
METRIC = "mlogloss"
MSS_COLUMNS = ("DateTime", "Name", "SexuponOutcome")  # 20.10/4
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))

FEATURES = ["Name", "AnimalType", "SexuponOutcome", "AgeuponOutcome", "Breed", "Color",
            "dayofweek", "month", "year"]
ENCODED = ["AnimalType", "SexuponOutcome", "Color"]
# Columns of the training table the dropna of cell 23 can still find a gap in.
GAPPY = ["AnimalID", "DateTime", "AnimalType", "SexuponOutcome", "Breed", "Color"]


def age_in_weeks(x: Any) -> float | None:
    if pd.isnull(x):
        return 0
    num = int(x.split(' ')[0])
    if 'year' in x:
        return num * 52
    elif 'month' in x:
        return num * 4.5
    elif 'week' in x:
        return num
    elif 'day' in x:
        return 1
    return None


def breed_type(x: str) -> int:
    if "Mix" in x:
        return 1
    return 0


def part_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.reset_index(drop=True).copy()
    df["Name"] = df["Name"].apply(lambda x: 0 if pd.isnull(x) else 1)
    df["AgeuponOutcome"] = df["AgeuponOutcome"].apply(lambda x: age_in_weeks(x))
    df["Breed"] = df["Breed"].apply(breed_type)
    date_time = pd.to_datetime(df["DateTime"])
    df["dayofweek"] = date_time.dt.dayofweek
    df["month"] = date_time.dt.month
    df["year"] = date_time.dt.year
    for column in ENCODED:
        df[column] = LabelEncoder().fit_transform(df[column])
    return df[FEATURES]


def complete_rows(train: pd.DataFrame) -> np.ndarray:
    """Cell 23: the training rows without a gap once Name and AgeuponOutcome are filled."""
    dates = pd.to_datetime(train["DateTime"])
    return (train[GAPPY].drop(columns="DateTime").notna().all(axis=1) & dates.notna()).to_numpy()


class AuthorFeatures(BaseEstimator, TransformerMixin):
    """Cells 8–31: the training table and the test table, each by its own code."""

    def __init__(self, first_part: int = 0) -> None:
        self.first_part = first_part

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorFeatures":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        cut = self.first_part or len(X)
        train = part_features(X.iloc[:cut])
        if cut >= len(X):
            return train
        return pd.concat([train, part_features(X.iloc[cut:])], ignore_index=True)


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
        ("features", AuthorFeatures()),
        ("model", RandomForestClassifier(n_estimators=1000, n_jobs=N_JOBS)),
    ])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    train, held = frame.loc[~test], frame.loc[test]
    train = train.loc[complete_rows(train)]
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    if "features" in pipeline.named_steps:
        pipeline.set_params(features__first_part=len(train))
    prepare, model = pipeline[:-1], pipeline.steps[-1][1]
    features = prepare.fit_transform(pd.concat([train, held]).drop(columns=[TARGET]))
    fit_rows, held_rows = features.iloc[:len(train)], features.iloc[len(train):]
    model.fit(fit_rows, train[TARGET].to_numpy())
    probabilities = model.predict_proba(held_rows)
    metric = log_loss(held[TARGET], probabilities, labels=model.classes_)
    return RunResult(
        float(metric), held.index.to_numpy(), model.classes_[np.asarray(probabilities).argmax(axis=1)]
    )
