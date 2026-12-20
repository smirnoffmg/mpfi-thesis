"""CES adapter: Kaggle kernel dblabs/fork-of-kernelce75741753 (E70, 03.11.2026).

shelter-animal-outcomes: what became of an animal leaving the Austin shelter (adoption,
death, euthanasia, return to owner, transfer). The notebook's model re-expressed as a
scikit-learn Pipeline; the notebook is not executed. Cell numbers are those of
fork-of-kernelce75741753.ipynb.

  features — the author's feature code over the rows it is given, kept as written:
             HasName = Name.str.isalpha(), a gap 0 (cell 3); SexuponOutcome gap
             'Unknown' (cell 3); AgeuponOutcome as days (year 365, month 30.5, week 7,
             day 1), a gap filled with the mean age of the same rows (cell 3: train with
             the train mean, test with the test mean); AggroBreed by the author's list of
             breed names (cell 10); DateTime rounded to the hour, HourSin and HourCos over
             hour/23 (cell 12); OnTheHour = (minute == 0) & (second == 0).astype(int)
             (cell 19, operator precedence kept); Dog, Male, Intact, SexUnknown (cell 13);
             weekend for Saturday and Sunday (cell 29); the eleven columns of cell 33.
             The author processes train and test apart, each with its own age mean; the
             step is fitted on nothing and computes the mean of whatever it transforms,
             so the training part gets its own mean in fit and the holdout its own in
             predict.
  model    — XGBClassifier(random_state=42, n_estimators=45), otherwise the library's
             defaults (cell 34), on the class labels coded in sorted order, as the
             author's xgboost did it with use_label_encoder; predict_proba is the
             submission (cell 37).

Not carried over: printing of the input listing and describe/head (cell 1), colour,
markings, purebred and hypoallergenic features (cells 6, 8, 10) and DayOfWeek
(cells 12, 29), none of which reaches cell 33; plots and printed counts (cells 4, 15,
17, 19, 21, 23, 25, 27, 30), the gain importance plot (cell 35), the submission file
(cell 37).

Behaviour on today's libraries (20.10/7), the same as the E71 check gives the original:
pd.to_datetime without infer_datetime_format (removed in pandas 3; the format is one and
the same everywhere), dt.round("h") for "H"; xgboost 2+ refuses string labels, so they
are coded 0–4 in sorted order, which is what the author's xgboost did inside fit.

The model is deterministic: subsample and colsample are 1, so random_state (the run's
model seed) draws nothing.

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
multiclass log loss (the competition's), predictions are the classes of highest
probability.
"""

import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.metrics import log_loss
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "dblabs/fork-of-kernelce75741753"
COMPETITION = "shelter-animal-outcomes"
TASK = "multiclass"
TARGET = "OutcomeType"
METRIC = "mlogloss"
MSS_COLUMNS = ("DateTime", "Name", "SexuponOutcome")  # 20.10/4
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))

FEATURES = ['HasName', 'AgeuponOutcome', 'AggroBreed', 'HourSin', 'HourCos', 'OnTheHour', 'Dog',
            'Male', 'Intact', 'SexUnknown', 'weekend']
CONVERT_DAYS = {'year': 365, 'years': 365, 'months': 30.5, 'month': 30.5, 'week': 7, 'weeks': 7,
                'days': 1, 'day': 1}
AGGRO_BREEDS = ('Staffordshire|Pit|Doberman|Chow|Rottweiler|German Shepherd|American Bulldog|'
                'Mastiff|Bullmastiff|Husky|Malamute|Akita|Boxer')


def _num_days(series: pd.Series) -> np.ndarray:
    split_df = pd.DataFrame(series.str.split(" ").to_list(), columns=['multiplier', 'days'])
    split_df['days'] = split_df['days'].map(CONVERT_DAYS)
    split_df['multiplier'] = split_df['multiplier'].astype(int)
    return (split_df['days'] * split_df['multiplier']).to_numpy()


def author_features(X: pd.DataFrame) -> pd.DataFrame:
    df = X.reset_index(drop=True).rename(columns={'Name': 'HasName'})
    df['HasName'] = pd.to_numeric(df['HasName'].str.isalpha())
    df['HasName'] = df['HasName'].fillna(0)
    df['SexuponOutcome'] = df['SexuponOutcome'].fillna('Unknown')
    df = df.fillna({'AgeuponOutcome': '9999 days'})
    df['AgeuponOutcome'] = _num_days(df['AgeuponOutcome'])
    df = df.replace({'AgeuponOutcome': {9999: np.nan}})
    df['AgeuponOutcome'] = df['AgeuponOutcome'].fillna(df['AgeuponOutcome'].mean())
    df['AggroBreed'] = 0
    df.loc[df['Breed'].str.contains(AGGRO_BREEDS), 'AggroBreed'] = 1
    df['DateTime'] = pd.to_datetime(df['DateTime'])
    df['Hour'] = df['DateTime'].dt.round("h").dt.hour
    df['HourSin'] = np.sin(2 * np.pi * df['Hour'] / 23.0)
    df['HourCos'] = np.cos(2 * np.pi * df['Hour'] / 23.0)
    df['Dog'] = df['AnimalType'].str.contains('Dog').astype(int)
    df['Male'] = df['SexuponOutcome'].str.contains("Male").astype(int)
    df['Intact'] = df['SexuponOutcome'].str.contains("Intact").astype(int)
    df['SexUnknown'] = df['SexuponOutcome'].str.contains("Unknown").astype(int)
    df['OnTheHour'] = (df['DateTime'].dt.minute == 0) & (df['DateTime'].dt.second == 0).astype(int)
    df['weekend'] = df['DateTime'].dt.weekday.isin([5, 6]).astype(int)
    return df[FEATURES]


class AuthorFeatures(BaseEstimator, TransformerMixin):
    """Cells 3–33 over the rows it is given; the age mean is that of the same rows."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorFeatures":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return author_features(X)


class LabelledXGB(ClassifierMixin, BaseEstimator):
    """Cell 34's XGBClassifier on labels coded in sorted order, as old xgboost coded them."""

    def __init__(self, n_estimators: int = 45, random_state: int = 42) -> None:
        self.n_estimators = n_estimators
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y: Any) -> "LabelledXGB":
        self.classes_, codes = np.unique(np.asarray(y), return_inverse=True)
        self.model_ = XGBClassifier(random_state=self.random_state, n_estimators=self.n_estimators,
                                    n_jobs=N_JOBS)
        self.model_.fit(X, codes)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return self.model_.predict_proba(X)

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
    return Pipeline([("features", AuthorFeatures()), ("model", LabelledXGB())])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    train, held = frame.loc[~test], frame.loc[test]
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    pipeline.fit(train.drop(columns=[TARGET]), train[TARGET])
    probabilities = pipeline.predict_proba(held.drop(columns=[TARGET]))
    classes = pipeline.classes_
    metric = log_loss(held[TARGET], probabilities, labels=classes)
    return RunResult(float(metric), held.index.to_numpy(), classes[probabilities.argmax(axis=1)])
