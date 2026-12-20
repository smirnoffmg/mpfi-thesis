"""CES adapter: Kaggle kernel albadr/shelter-animal-exploration (E70, 01.11.2026).

shelter-animal-outcomes: what became of an animal leaving the Austin shelter (adoption,
death, euthanasia, return to owner, transfer). The notebook's last submission
re-expressed as a scikit-learn Pipeline; the notebook is not executed. Cell numbers are
those of shelter-animal-exploration.ipynb.

The notebook writes three submissions: the labels and the probabilities of `rf` (cells
29–32) and the probabilities of `rf2`, a forest without Breed and Color (cells 33–35).
It names none of them as chosen, so the last one, `rf2`, is carried over (21.10/1).

  features — the author's code for the training table and for the test table, kept as
             written, so the parts are processed apart (cells 6, 8, 14–15, 17–21 and
             25–28); it is given every row at once, the training part first, the holdout
             after (`first_part` rows).
             Training part: SexuponOutcome gaps filled with "Unknown" (cell 6); age
             strings turned into years by label_age (cells 14–15; a string it does not
             list, "19 years" or a gap, gives NaN); AnimalType and SexuponOutcome label
             encoded (cell 18); day of week, month and year of DateTime (cells 8, 19);
             gaps filled with -1 (cell 21).
             Holdout: AnimalType and SexuponOutcome label encoded by encoders fitted
             again on the holdout itself (cell 26: fit_transform on Xtest; SexuponOutcome
             is not filled there); age by label_age (cell 26); day of week, month and
             year taken from the training table's dates, `xdt`, not from the holdout's
             own `xtt` (cell 27) — pandas aligns them by row number, so holdout row i
             gets the dates of training row i, and a row past the end of the training
             table would get NaN; gaps filled with -1 (cell 28). Kept as written.
             Breed and Color are encoded in cells 18 and 26 but dropped before rf2
             (cells 33, 35), so they are not built here.
  model    — RandomForestClassifier(n_estimators=1000), the library's other defaults,
             fitted on AnimalType, SexuponOutcome, Agecat, dow, month, year (cell 33).
             The author sets no random_state; the run's model seed is set as it.

The holdout's age column is named AgeCat by the author and Agecat in training; the
scikit-learn of 2016 matched columns by position, today's checks the names, so both
parts use one name here (the order is the same, cells 20, 27, 35).

Not carried over: listing ../input and head (cells 0, 1); plots and counts (cells 2–5,
7, 9–13, 16, and the plot lines of cells 6, 8); the forest `rf` on all features, its
learning curve and 10-fold cross-validation (cells 22–24), whose predictions go only to
the first two submissions (cells 29–32); the training accuracy of rf2 (cell 34); the
submission files.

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

NAME = "albadr/shelter-animal-exploration"
COMPETITION = "shelter-animal-outcomes"
TASK = "multiclass"
TARGET = "OutcomeType"
METRIC = "mlogloss"
MSS_COLUMNS = ("DateTime", "Name", "SexuponOutcome")  # 20.10/4
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))

# label_age of cell 14, string by string; any other value falls through to None.
AGES = {
    **{f"{n} years": float(n) for n in [0, *range(2, 19), 20]},
    "1 year": 1.0,
    "1 month": 1 / 12,
    **{f"{n} months": n / 12 for n in range(2, 12)},
    "1 week": 1 / 48,
    "1 weeks": 1 / 48,
    **{f"{n} weeks": n / 48 for n in range(2, 6)},
    "1 day": 1 / 336,
    **{f"{n} days": n / 336 for n in range(2, 7)},
}
FEATURES = ["AnimalType", "SexuponOutcome", "Agecat", "dow", "month", "year"]


def _dates(date_time: pd.Series) -> pd.DataFrame:
    xdt = pd.to_datetime(date_time)
    return pd.DataFrame({"dow": xdt.dt.dayofweek, "month": xdt.dt.month, "year": xdt.dt.year})


def train_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.reset_index(drop=True)
    sex = df["SexuponOutcome"].fillna("Unknown")
    X = pd.DataFrame({
        "AnimalType": LabelEncoder().fit_transform(df["AnimalType"]),
        "SexuponOutcome": LabelEncoder().fit_transform(sex),
        "Agecat": df["AgeuponOutcome"].map(AGES).astype(float),
    })
    return pd.concat([X, _dates(df["DateTime"])], axis=1)[FEATURES].fillna(-1)


def test_features(df: pd.DataFrame, train_dates: pd.Series) -> pd.DataFrame:
    df = df.reset_index(drop=True)
    X = pd.DataFrame({
        "AnimalType": LabelEncoder().fit_transform(df["AnimalType"]),
        "SexuponOutcome": LabelEncoder().fit_transform(df["SexuponOutcome"]),
        "Agecat": df["AgeuponOutcome"].map(AGES).astype(float),
    })
    dates = _dates(train_dates.reset_index(drop=True)).reindex(X.index)
    return pd.concat([X, dates], axis=1)[FEATURES].fillna(-1)


class AuthorFeatures(BaseEstimator, TransformerMixin):
    """Cells 6–28: the training table and the test table, each by its own code."""

    def __init__(self, first_part: int = 0) -> None:
        self.first_part = first_part

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorFeatures":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        cut = self.first_part or len(X)
        train = train_features(X.iloc[:cut])
        if cut >= len(X):
            return train
        test = test_features(X.iloc[cut:], X["DateTime"].iloc[:cut])
        return pd.concat([train, test], ignore_index=True)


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
