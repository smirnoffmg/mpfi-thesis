"""CES adapter: Kaggle kernel payoub/slowly-learning-ml (E70, 05.11.2026).

shelter-animal-outcomes: the outcome of an animal leaving the Austin shelter (five
classes). The script's model re-expressed as a scikit-learn Pipeline; the script is not
executed. Line numbers are those of slowly-learning-ml.py.

  munge  — the author's munge() (lines 8–48), kept as written: HasName from Name,
           AnimalType 0/1, SexuponOutcome to codes 1–5 (missing 0), AgeuponOutcome to
           days with the gaps filled by the median of the table being munged (line 36),
           year, month, day, hour and minute cut from DateTime, Name+Gender,
           Type+Gender and IsMix ("mix" in Breed); Name, Breed, Color, DateTime and
           AgeuponOutcome dropped, and the animal's id (lines 15, 74). The author munges
           train and test apart (lines 71–72), so the age median of the test is the
           test's own; this step is stateless and munges whatever table it is given,
           the training part when fitting and the holdout when predicting.
  model  — RandomForestClassifier(n_estimators 400, max_features 'auto') on every
           training row (lines 83–84); 'auto' was 'sqrt' for classifiers and was
           removed in scikit-learn 1.3. The author sets no seed; here the run's model
           seed (01.11 a). It fits on CES_N_JOBS threads; ces_runner makes it
           predict on one, so two runs of one seed agree to the last bit.

The author maps OutcomeType to 0, 2, 3, 4, 5 (line 16) and names the predict_proba
columns Adoption, Died, Euthanasia, Return_to_owner, Transfer (line 87): the sorted codes
and the sorted names give the same class order, so the forest is fitted on the names.

Not carried over: the grid search of lines 50–59 and 80 — its best parameters are only
printed, and line 83 fits the forest with hand-typed ones; the printout of the submission
and the file (lines 87–96).

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
multi-class log loss (the competition's), predictions are the most probable classes.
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

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "payoub/slowly-learning-ml"
COMPETITION = "shelter-animal-outcomes"
TASK = "multiclass"
TARGET = "OutcomeType"
METRIC = "mlogloss"
MSS_COLUMNS = ("DateTime", "Name", "SexuponOutcome")  # 20.10/4
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))
GENDER = {'Neutered Male': 1, 'Spayed Female': 2, 'Intact Male': 3, 'Intact Female': 4,
          'Unknown': 5, np.nan: 0}


def _agetodays(x: Any) -> float | None:
    try:
        y = x.split()
    except:  # noqa: E722 - the author's bare except: a missing age is a float NaN
        return None
    if 'year' in y[1]:
        return float(y[0]) * 365
    elif 'month' in y[1]:
        return float(y[0]) * (365 / 12)
    elif 'week' in y[1]:
        return float(y[0]) * 7
    elif 'day' in y[1]:
        return float(y[0])
    return None


def munge(data: pd.DataFrame) -> pd.DataFrame:
    data = data.drop(columns=['AnimalID'])
    data['HasName'] = data['Name'].fillna(0)
    data.loc[data['HasName'] != 0, "HasName"] = 1
    data['HasName'] = data['HasName'].astype(int)
    data['AnimalType'] = data['AnimalType'].map({'Cat': 0, 'Dog': 1})
    data['SexuponOutcome'] = data['SexuponOutcome'].map(GENDER)
    data['AgeInDays'] = data['AgeuponOutcome'].map(_agetodays)
    data.loc[(data['AgeInDays'].isnull()), 'AgeInDays'] = data['AgeInDays'].median()
    data['Year'] = data['DateTime'].str[:4].astype(int)
    data['Month'] = data['DateTime'].str[5:7].astype(int)
    data['Day'] = data['DateTime'].str[8:10].astype(int)
    data['Hour'] = data['DateTime'].str[11:13].astype(int)
    data['Minute'] = data['DateTime'].str[14:16].astype(int)
    data['Name+Gender'] = data['HasName'] + data['SexuponOutcome']
    data['Type+Gender'] = data['AnimalType'] + data['SexuponOutcome']
    data['IsMix'] = data['Breed'].str.contains('mix', case=False).astype(int)
    return data.drop(['AgeuponOutcome', 'Name', 'Breed', 'Color', 'DateTime'], axis=1)


class Munge(BaseEstimator, TransformerMixin):
    """Lines 8–48 on the table it is given, as the author munges train and test apart."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "Munge":
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        return munge(X.copy()).to_numpy(dtype=float)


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
        ("munge", Munge()),
        ("model", RandomForestClassifier(n_estimators=400, max_features='sqrt', n_jobs=N_JOBS)),
    ])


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
