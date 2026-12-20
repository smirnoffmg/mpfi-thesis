"""CES adapter: Kaggle kernel janezou2009/animalsheltermlbyjane (E70).

shelter-animal-outcomes: the outcome of a shelter animal (five classes). The notebook's
XGBoost model re-expressed as a scikit-learn Pipeline; the notebook is not executed. Cell
numbers are those of original/animalsheltermlbyjane.ipynb.

  filter   — rows with a missing SexuponOutcome leave the training part (cell 11, in `run`).
  features — both parts: DateTime parsed (cells 13, 77), HasName from Name (16, 78), Dog 1 and
             Cat 0 (19, 79), AgeInDays by calc_age with 0 replaced by 90 (22, 23, 26, 80, 81),
             Date (27, 28, 82, 83), Neutered and Sex codes (30, 32, 84, 86), month, Season and
             weekday (33, 35, 36, 37, 87, 88), the first word of Color and Breed (38, 39, 89,
             90), a one-hot fitted on the training part and ignoring unseen values (42-46, 93-96),
             the seven other columns before the one-hot ones (47, 48, 97, 98). Training casts
             at cells 20 and 34 (HasName stays float: cell 20 casts df, not X); the holdout
             gets fillna(0) and astype(int) instead (cells 100, 101).
             Cell 84 is kept as written: the threshold is 155 where training has 183, and its
             second branch reads the age of the training frame `X`, aligned by row label.
  model    — XGBClassifier(multi:softmax, enable_categorical, otherwise defaults) stopping
             after 10 rounds on aucpr of a fifth of the rows given to it (train_test_split
             with the author's random_state 42, stratified on the outcome strings, cells 53, 65);
             its test prediction is cell 103.

Not transferred, with the reason: info, describe and head displays (cells 6-8, 21, 24, 29, 31,
41, 45, 49, 51, 54, 74, 75, 85, 92, 95, 99, 106): nothing reaches the submission; the mean and
median printed in cell 25; Time (cells 27, 28, 82, 83, coerced and dropped at cells 40 and 91,
no error possible, from reading the code); the five random forests (cells 58-62), whose scores cell 70 rejects in favour
of XGBoost and which predict nothing submitted (21.10/1), kept in the original (E71); plots
(cells 68, 69); accuracy (cells 66, 67); the csv of labels (cells 104-107), whose 'Return to Owner'
misspells the class and whose single column the competition does not score.

Behaviour on today's libraries (20.10/7), the same as original-env gives the original: strings
as object columns, sparse_output, early stopping and the metric on the estimator. xgboost
default seed 0 is replaced by the run seed.

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`). The author submits
labels to a log-loss competition, so the metric is mlogloss on predict_proba (softmax of the
margins under multi:softmax) and predictions are the labels; RunResult carries the classes 0-4.

Data: the competition's training frame as check-data built it (E65), cached as
<data_dir>/frame.parquet on first load.
"""

import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.metrics import log_loss
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "janezou2009/animalsheltermlbyjane"
COMPETITION = "shelter-animal-outcomes"
TASK = "multiclass"
TARGET = "OutcomeType"
METRIC = "mlogloss"
MSS_COLUMNS = ("DateTime", "Name", "SexuponOutcome")  # 20.10/4
# The wrapper hides the booster; these are xgboost's defaults, which the author leaves.
MODEL_PARAMS = ("max_depth", "n_estimators")
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))
OUTCOME_CODES = {"Adoption": 4, "Transfer": 3, "Return_to_owner": 2, "Euthanasia": 1, "Died": 0}
AGE_UNKNOWN_DAYS = 90
NEUTER_AGE_TRAIN = 183
NEUTER_AGE_TEST = 155
OTHER_COLUMNS = ["AnimalType", "HasName", "AgeInDays", "Neutered", "Sex", "Season", "weekday"]
ONE_HOT_COLUMNS = ["FirstColor", "FirstBreed"]


def calc_age(x: Any) -> int:
    x = str(x)
    if x == "nan":
        return 0
    age = int(x.split()[0])
    if x.find("year") > -1:
        return age * 365
    if x.find("month") > -1:
        return age * 30
    if x.find("week") > -1:
        return age * 7
    if x.find("day") > -1:
        return age
    return 0


def season(month: int) -> int:
    if month <= 3:
        return 1
    if month <= 6:
        return 2
    if month <= 9:
        return 3
    return 4


def _objects(X: pd.DataFrame) -> pd.DataFrame:
    """Strings as object columns, as the author's pandas read them: AnimalType takes integers."""
    return X.astype({c: object for c in X.columns if pd.api.types.is_string_dtype(X[c])})


def _shared_steps(part: pd.DataFrame) -> pd.DataFrame:
    """Cells 13, 16, 19, 23, 26, 27-28 and 77-83: what both parts get before the neuter code."""
    part = part.copy()
    part["DateTime"] = pd.to_datetime(part["DateTime"])
    part.loc[part["Name"].isnull(), "HasName"] = 0
    part.loc[part["Name"].notnull(), "HasName"] = 1
    part.loc[part["AnimalType"] == "Dog", "AnimalType"] = 1
    part.loc[part["AnimalType"] == "Cat", "AnimalType"] = 0
    part["AgeInDays"] = part["AgeuponOutcome"].apply(calc_age)
    part.loc[part["AgeInDays"] == 0, "AgeInDays"] = AGE_UNKNOWN_DAYS
    part["Date"] = pd.to_datetime(part["DateTime"].dt.date)
    return part


def _sex_codes(part: pd.DataFrame) -> pd.DataFrame:
    """Cells 30, 32, 33, 84, 86, 87: the branches both parts share, in the author's order."""
    sex = part["SexuponOutcome"]
    part.loc[sex.str.startswith("Intact", na=False), "Neutered"] = 0
    part.loc[sex.str.startswith("Neutered", na=False), "Neutered"] = 1
    part.loc[sex.str.startswith("Spayed", na=False), "Neutered"] = 1
    part.loc[sex.str.contains("Male", na=False), "Sex"] = 0
    part.loc[sex.str.contains("Female", na=False), "Sex"] = 1
    part.loc[sex.str.contains("Unknown", na=False), "Sex"] = 2
    part["month"] = part["Date"].dt.month
    return part


def _calendar_and_names(part: pd.DataFrame) -> pd.DataFrame:
    """Cells 36-39, 87-90."""
    part["Season"] = part["month"].apply(season)
    part["weekday"] = part["DateTime"].apply(lambda x: x.weekday())
    part["FirstColor"] = part["Color"].str.split("/| |,").str[0]
    part["FirstBreed"] = part["Breed"].str.split("/| |,").str[0]
    return part


class AuthorFeatures(BaseEstimator, TransformerMixin):
    """Cells 11-49 on the training part, cells 76-101 on the holdout."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorFeatures":
        self.fit_transform(X, y)
        return self

    def _encoded(self, part: pd.DataFrame, others: pd.DataFrame) -> pd.DataFrame:
        names = self.encoder_.get_feature_names_out(ONE_HOT_COLUMNS)
        one_hot = pd.DataFrame(self.encoder_.transform(part[ONE_HOT_COLUMNS]), columns=names)
        one_hot.index = part.index
        encoded = pd.concat([others, one_hot], axis=1)
        encoded.columns = encoded.columns.astype(str)
        return encoded

    def fit_transform(self, X: pd.DataFrame, y: Any = None, **_: Any) -> pd.DataFrame:
        part = _shared_steps(_objects(X))
        part["AnimalType"] = part["AnimalType"].astype("int")
        unknown = part["SexuponOutcome"] == "Unknown"
        part.loc[unknown & (part["AgeInDays"] < NEUTER_AGE_TRAIN), "Neutered"] = 0
        part = _sex_codes(part)
        part.loc[unknown & (part["AgeInDays"] >= NEUTER_AGE_TRAIN), "Neutered"] = 2
        part["Neutered"] = part["Neutered"].astype("int")
        part["Sex"] = part["Sex"].astype("int")
        part["month"] = part["month"].astype("int")
        part = _calendar_and_names(part)
        self.train_age_ = part["AgeInDays"]
        self.encoder_ = OneHotEncoder(handle_unknown="ignore", categories="auto", sparse_output=False)
        self.encoder_.fit(part[ONE_HOT_COLUMNS])
        return self._encoded(part, part[OTHER_COLUMNS])

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        part = _shared_steps(_objects(X))
        unknown = part["SexuponOutcome"] == "Unknown"
        part.loc[unknown & (part["AgeInDays"] < NEUTER_AGE_TEST), "Neutered"] = 0
        part = _sex_codes(part)
        # Cell 84 tests the age of the training frame `X`, aligned by row label; kept.
        part.loc[unknown & (self.train_age_ >= NEUTER_AGE_TEST), "Neutered"] = 2
        part = _calendar_and_names(part)
        return self._encoded(part, part[OTHER_COLUMNS]).fillna(0).astype(int)


class EarlyStoppedXGB(ClassifierMixin, BaseEstimator):
    """Cells 53, 65: multi:softmax, stopping after 10 rounds on aucpr of a fifth of the rows."""

    def __init__(self, max_depth: int = 6, n_estimators: int = 100, random_state: int = 0) -> None:
        self.max_depth = max_depth
        self.n_estimators = n_estimators
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y: Any) -> "EarlyStoppedXGB":
        # Stratified on the author's strings: their sorted order sets the split's draw.
        codes = pd.Series(y, index=X.index).map(OUTCOME_CODES)
        X_fit, X_valid, y_fit, y_valid = train_test_split(
            X, codes, test_size=0.2, random_state=42, stratify=y
        )
        self.model_ = xgb.XGBClassifier(
            objective="multi:softmax",
            enable_categorical=True,
            early_stopping_rounds=10,
            eval_metric="aucpr",
            max_depth=self.max_depth,
            n_estimators=self.n_estimators,
            random_state=self.random_state,
            n_jobs=N_JOBS,
        )
        self.model_.fit(X_fit, y_fit, verbose=False, eval_set=[(X_valid, y_valid)])
        self.classes_ = self.model_.classes_
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return self.model_.predict_proba(X)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.model_.predict(X)


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    return Pipeline([("features", AuthorFeatures()), ("model", EarlyStoppedXGB())])


def fit_holdout(
    pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int
) -> tuple[pd.Index, np.ndarray]:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    # The labels of the author's two csv files: positions in each part, which cell 84 joins by.
    train = frame.loc[~test].reset_index(drop=True)
    held = frame.loc[test].reset_index(drop=True)
    kept = train[train["SexuponOutcome"].notnull()]
    pipeline.fit(kept.drop(columns=[TARGET]), kept[TARGET].to_numpy(dtype=object))
    return frame.index[test], pipeline.predict_proba(held.drop(columns=[TARGET]))


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    ids, probabilities = fit_holdout(pipeline, frame, model_seed, split_seed)
    truth = frame.loc[ids, TARGET].map(OUTCOME_CODES).to_numpy()
    metric = log_loss(truth, probabilities, labels=sorted(OUTCOME_CODES.values()))
    return RunResult(float(metric), ids.to_numpy(), probabilities.argmax(axis=1))
