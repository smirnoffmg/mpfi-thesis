"""CES adapter: Kaggle kernel toshiakikunitomi/shelter-animal-outcomes-gw (E70).

shelter-animal-outcomes: the outcome of an animal leaving the Austin shelter, five
classes. The notebook's random forest re-expressed as a scikit-learn Pipeline; the
notebook is not executed. Cell numbers are those of shelter-animal-outcomes-gw.ipynb.

  features — the author's preprocessing, kept as written and applied to each part on
             its own, as the notebook does for train (cells 14–25) and test (cell 34):
             Name filled with 0 and turned into has_name (cell 14); every column's gaps
             filled with that part's most frequent value, `value_counts().index[0]`
             (cell 15 on train, cell 34 on test — the test is filled with its own
             statistics); AnimalID dropped (cells 17, 34); multi_colors — '/' in Color
             (cell 21); breed_type — 'mix' if Breed contains "Mix", else 'pure' (cell 22);
             age_numeric from AgeuponOutcome by the author's age_converter (cell 23:
             'N day' → N, 'N week' → 7N, 'N month' → 28N, 'N year' → 336N, zero counts
             as 1, 7, 30, 365 days); Breed, Color, DateTime dropped; the remaining text
             columns one-hot encoded by pd.get_dummies of that part alone, dummies first,
             then has_name, multi_colors, age_numeric (cells 25, 34).
  model    — RandomForestClassifier(n_estimators=100, max_depth=9, random_state=0)
             fitted on the whole training part (cells 28–29); the submission is its
             predict_proba on the test (cells 36, 39).

Behaviour on today's libraries (20.10/7), the same as the E71 check gives the original
without any compatibility patch: pandas 3 reads text as `str`; fillna(0) on Name turns
the column into object (has_name stays right), and select_dtypes(include=['object'])
still selects `str` columns (a Pandas4Warning, no change in the result).

Author's choices typed in by hand (04.11 j): n_estimators 100 and max_depth 9; the
"Mix" pattern; the age units.

Not carried over: the plots and the EDA copy `train_name` of cells 4–10, the
missing-value and category counts (cells 12, 19), the training-set accuracy and log loss
(cell 29) and the feature-importance plot (cell 30), the submission file (cells 38–40).

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
mlogloss as the competition scores it, predictions are the argmax class.

Data: the competition's training frame as check-data built it (E65, OutcomeSubtype
dropped as a train-only column), cached as <data_dir>/frame.parquet on first load.
"""

import os
import re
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

NAME = "toshiakikunitomi/shelter-animal-outcomes-gw"
COMPETITION = "shelter-animal-outcomes"
TASK = "multiclass"
TARGET = "OutcomeType"
METRIC = "mlogloss"
MSS_COLUMNS = ("DateTime", "Name", "SexuponOutcome")  # 20.10/4
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))


def age_converter(row: pd.Series) -> int | None:
    age_string = row['AgeuponOutcome']
    [age, unit] = age_string.split(" ")
    unit = unit.lower()
    if ("day" in unit):
        if age == '0':
            return 1
        return int(age)
    if ("week" in unit):
        if (age) == '0':
            return 7
        return int(age) * 7
    elif ("month" in unit):
        if (age) == '0':
            return 30
        return int(age) * 4 * 7
    elif ("year" in unit):
        if (age) == '0':
            return 365
        return int(age) * 4 * 12 * 7
    return None


class AuthorFeatures(BaseEstimator, TransformerMixin):
    """Cells 14–25 (train) and 34 (test): each part is processed on its own."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorFeatures":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        part = X.copy()
        part['Name'] = part[['Name']].fillna(value=0)
        part['has_name'] = (part['Name'] != 0).astype('int64')
        part = part.drop('Name', axis=1)
        part = part.apply(lambda x: x.fillna(x.value_counts().index[0]))
        part = part.drop('AnimalID', axis=1)
        part['multi_colors'] = part['Color'].apply(lambda x: 1 if '/' in x else 0)
        part['breed_type'] = part.Breed.str.extract('({})'.format('|'.join(['Mix'])),
                                                    flags=re.IGNORECASE, expand=False).str.lower().fillna('pure')
        part['age_numeric'] = part.apply(age_converter, axis=1)
        part = part.drop('AgeuponOutcome', axis=1)
        part = part.drop(['Breed', 'Color', 'DateTime'], axis=1)
        categorical = part.select_dtypes(include=['object']).columns
        dummies = pd.get_dummies(part[categorical])
        final = pd.concat([dummies, part], axis=1)
        return final.drop(['AnimalType', 'breed_type', 'SexuponOutcome'], axis=1)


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
        ("model", RandomForestClassifier(n_estimators=100, max_depth=9, random_state=0,
                                         n_jobs=N_JOBS)),
    ])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    features = frame.drop(columns=[TARGET])
    pipeline.fit(features.loc[~test], frame.loc[~test, TARGET])
    probabilities = pipeline.predict_proba(features.loc[test])
    classes = np.asarray(pipeline.classes_, dtype=str)
    metric = log_loss(frame.loc[test, TARGET], probabilities, labels=classes)
    return RunResult(
        float(metric), frame.index[test].to_numpy(), classes[np.argmax(probabilities, axis=1)]
    )
