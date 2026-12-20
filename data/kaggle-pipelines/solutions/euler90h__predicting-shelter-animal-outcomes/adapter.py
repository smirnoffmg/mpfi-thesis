"""CES adapter: Kaggle kernel euler90h/predicting-shelter-animal-outcomes (E70 rules, 03.11.2026).

shelter-animal-outcomes: how an animal leaves the Austin shelter (adoption, death,
euthanasia, return to owner, transfer). The notebook's model re-expressed as a
scikit-learn Pipeline; the notebook is not executed. Cell numbers are those of
predicting-shelter-animal-outcomes.ipynb.

  features — cells 16 and 18–19, kept as written: a LabelEncoder per text column
             (AgeuponOutcome, Color, Breed, AnimalType, SexuponOutcome, Name), fitted on
             the training and test rows together (cell 16 concatenates them); is_mix
             (1 if "Mix" in Breed); year, month and day parsed from DateTime with
             strptime; DateTime and AnimalID dropped. Like the author's concatenation the
             encoders are fitted on every row at once, training part and holdout (their
             features only, never the target), so codes are the same as in the notebook.
  model    — GradientBoostingClassifier(n_estimators=100), the library defaults
             otherwise (cells 26–27), fitted on every training row. The author sets no
             seed; here the run's model seed is its random_state (decision 01.11 a).

The target is given to the model as the outcome strings: the author's integer codes
from the OutcomeType encoder (cell 16, fitted on train and test outcomes, NaN for test
rows) are the same sorted order, so the classes and the probability columns coincide.

Not carried over: summary statistics and plots (cells 4–12), age_outcome_to_days
(cell 14, defined, never called), the encoder of OutcomeSubtype (cells 16, 18: the
column is not in the competition frame, 12.10/12, and is dropped before the model in
cell 19), the cross-validated scores of the five candidate models (cells 20–26, they
only print), feature importances (cell 27) and the submission file (cells 31–32).

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
mlogloss (the competition's), predictions are the argmax outcome.

Data: the competition's training frame as check-data built it (E65), cached as
<data_dir>/frame.parquet on first load.
"""

import datetime
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import log_loss
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "euler90h/predicting-shelter-animal-outcomes"
COMPETITION = "shelter-animal-outcomes"
TASK = "multiclass"
TARGET = "OutcomeType"
METRIC = "mlogloss"
MSS_COLUMNS = ("DateTime", "Name", "SexuponOutcome")  # 20.10/4
SPLIT_SEED = kaggle.SPLIT_SEED

ENCODED = ("AgeuponOutcome", "Color", "Breed", "AnimalType", "SexuponOutcome", "Name")
FORMAT = "%Y-%m-%d %H:%M:%S"


class AuthorFeatures(BaseEstimator, TransformerMixin):
    """Cells 16, 18–19: label codes over the rows it is fitted on, is_mix, date parts."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorFeatures":
        self.encoders_ = {c: LabelEncoder().fit(X[c]) for c in ENCODED}
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()
        df['AgeuponOutcome'] = self.encoders_['AgeuponOutcome'].transform(df.AgeuponOutcome)
        df['Color'] = self.encoders_['Color'].transform(df.Color)
        df['is_mix'] = df.Breed.apply(lambda x: 1 if 'Mix' in x else 0)
        df['Breed'] = self.encoders_['Breed'].transform(df.Breed)
        df['AnimalType'] = self.encoders_['AnimalType'].transform(df.AnimalType)
        df['SexuponOutcome'] = self.encoders_['SexuponOutcome'].transform(df.SexuponOutcome)
        df['Name'] = self.encoders_['Name'].transform(df.Name)
        df['year'] = df.DateTime.apply(lambda x: datetime.datetime.strptime(x, FORMAT).year)
        df['month'] = df.DateTime.apply(lambda x: datetime.datetime.strptime(x, FORMAT).month)
        df['day'] = df.DateTime.apply(lambda x: datetime.datetime.strptime(x, FORMAT).day)
        return df.drop(['DateTime', 'AnimalID'], axis=1)


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    return Pipeline([("features", AuthorFeatures()),
                     ("model", GradientBoostingClassifier(n_estimators=100, random_state=0))])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    train, held = frame.loc[~test], frame.loc[test]
    prepare, model = pipeline[:-1], pipeline.steps[-1][1]
    prepare.fit(pd.concat([train, held]).drop(columns=[TARGET]))
    model.fit(prepare.transform(train.drop(columns=[TARGET])), train[TARGET])
    probabilities = model.predict_proba(prepare.transform(held.drop(columns=[TARGET])))
    metric = log_loss(held[TARGET], probabilities, labels=model.classes_)
    # A fixed-width string array: an object array would need pickling to be stored in .npz.
    predicted = model.classes_[probabilities.argmax(axis=1)].astype(str)
    return RunResult(float(metric), held.index.to_numpy(), predicted)
