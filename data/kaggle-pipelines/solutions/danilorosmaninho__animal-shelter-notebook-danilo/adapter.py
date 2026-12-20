"""CES adapter: Kaggle kernel danilorosmaninho/animal-shelter-notebook-danilo (E70, 05.11.2026).

shelter-animal-outcomes: the outcome of an animal leaving the Austin shelter (five
classes). The notebook's submitted model re-expressed as a scikit-learn Pipeline; the
notebook is not executed. Cell numbers are those of animal-shelter-notebook-danilo.ipynb.

  features — the author's per-row recoding, kept as written: AgeuponOutcome in years,
             rounded to 0.1, a missing age 0 (cell 7, `age_to_years`); SexuponOutcome
             filled with 'Unknown' and split into IsIntact (−1 unknown, 1 intact, 0
             otherwise) and IsFemale (1 female, 0 male, −1 unknown; cell 17); Name into
             HasName (0 missing, 1 otherwise; cell 21); AnimalType into IsCat (cell 24);
             AnimalID, DateTime, Breed and Color dropped (cell 32). Columns in the order
             the author's X has them: HasName, IsCat, IsFemale, AgeuponOutcome, IsIntact.
             Nothing is fitted: training part and holdout are recoded row by row.
  model    — RandomForestClassifier(criterion='entropy', max_leaf_nodes=83,
             min_samples_split=10, n_estimators=173, random_state=42), fitted on the whole
             training table and asked for predict_proba on the test table (cell 41); the
             probabilities are the submission (cell 46). The hyperparameters come from the
             author's BayesSearchCV on the full Kaggle train, commented out in cell 38 and
             typed in by hand (04.11 j).

Not carried over: EDA, tables and plots (cells 2–6, 8–16, 18–20, 22–23, 25–31), which only
look at the training data (the colour and hair-length groupings of cells 25–30 end in
"the feature will be dropped"); the model comparison on the author's 80/20 split (cells
33–40: k-NN, decision tree, forest and XGBoost scored by log loss, AdaBoost commented
out), which only prints scores; the confusion matrix and SHAP plots (cells 42–45); the
submission file (cell 46). The forest is fitted on CES_N_JOBS threads and predicts on one
(ces_runner.adapter.predict_forests_on_one_thread), so a seed gives one answer.

pandas 3 (20.10/7): `df[col].fillna(..., inplace=True)` on a selected column does nothing
under Copy-on-Write, so the fills of cells 17 and 21 are written as assignments, which is
what the author's pandas did; text columns are recoded as object columns, as pandas read
them then, so that numbers can be written into them.

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), stratified
by OutcomeType; metric multiclass log loss, as the competition scores it; predictions are
the most probable outcome.

Data: the competition's training frame as check-data built it (E65; OutcomeSubtype is a
training-only column and is not in it, 12.10/12), cached as <data_dir>/frame.parquet on
first load.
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

NAME = "danilorosmaninho/animal-shelter-notebook-danilo"
COMPETITION = "shelter-animal-outcomes"
TASK = "multiclass"
TARGET = "OutcomeType"
METRIC = "mlogloss"
MSS_COLUMNS = ("DateTime", "Name", "SexuponOutcome")  # 20.10/4
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))
DROPPED = ["AnimalID", "DateTime", "Breed", "Color"]


def age_to_years(item: Any) -> np.ndarray:
    """Cell 7, as written."""
    if type(item) is str:
        item = [item]
    ages_in_years = np.zeros(len(item))
    for i in range(len(item)):
        if type(item[i]) is str:
            if 'day' in item[i]:
                ages_in_years[i] = int(item[i].split(' ')[0]) / 365
            if 'week' in item[i]:
                ages_in_years[i] = int(item[i].split(' ')[0]) / 52.1429
            if 'month' in item[i]:
                ages_in_years[i] = int(item[i].split(' ')[0]) / 12
            if 'year' in item[i]:
                ages_in_years[i] = int(item[i].split(' ')[0])
        else:
            ages_in_years[i] = 0
    return ages_in_years


def _recode(df: pd.DataFrame) -> pd.DataFrame:
    df['AgeuponOutcome'] = age_to_years(df['AgeuponOutcome']).round(1)

    df['SexuponOutcome'] = df['SexuponOutcome'].fillna('Unknown')
    df['IsIntact'] = df.loc[df['SexuponOutcome'] == 'Unknown', 'SexuponOutcome']
    df.loc[~df['IsIntact'].isnull(), 'IsIntact'] = -1
    df.loc[df['SexuponOutcome'].str.contains('Intact'), 'IsIntact'] = 1
    df['IsIntact'] = df['IsIntact'].fillna(0)
    df['IsIntact'] = pd.to_numeric(df['IsIntact'])

    df = df.rename(columns={'SexuponOutcome': 'IsFemale'})
    df.loc[df['IsFemale'].str.contains('Female'), 'IsFemale'] = '1'
    df.loc[df['IsFemale'].str.contains('Male'), 'IsFemale'] = 0
    df.loc[df['IsFemale'] == 'Unknown', 'IsFemale'] = -1
    df['IsFemale'] = pd.to_numeric(df['IsFemale'])

    df = df.rename(columns={'Name': 'HasName'})
    df['HasName'] = df['HasName'].fillna(0)
    df.loc[df['HasName'] != 0, 'HasName'] = 1
    df['HasName'] = pd.to_numeric(df['HasName'])

    df = df.rename(columns={'AnimalType': 'IsCat'})
    df.loc[df['IsCat'] == 'Cat', 'IsCat'] = 1
    df.loc[df['IsCat'] != 1, 'IsCat'] = 0
    df['IsCat'] = pd.to_numeric(df['IsCat'])

    return df.drop(DROPPED, axis=1)


class AuthorFeatures(BaseEstimator, TransformerMixin):
    """Cells 7, 17, 21, 24 and 32: a row-by-row recoding, nothing fitted."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorFeatures":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.reset_index(drop=True)
        X = X.astype({c: object for c in X.columns if pd.api.types.is_string_dtype(X[c])})
        return _recode(X)


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    forest = RandomForestClassifier(criterion='entropy', max_leaf_nodes=83, min_samples_split=10,
                                    n_estimators=173, random_state=42, n_jobs=N_JOBS)
    return Pipeline([("features", AuthorFeatures()), ("model", forest)])


def probabilities(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int,
                  split_seed: int) -> tuple[np.ndarray, np.ndarray]:
    """The submission's per-class probabilities on the holdout, and the holdout mask."""
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    features = frame.drop(columns=[TARGET])
    pipeline.fit(features.loc[~test], frame.loc[~test, TARGET].to_numpy())
    return pipeline.predict_proba(features.loc[test]), test


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    proba, test = probabilities(pipeline, frame, model_seed, split_seed)
    classes = pipeline.classes_
    metric = log_loss(frame.loc[test, TARGET], proba, labels=classes)
    return RunResult(float(metric), frame.index[test].to_numpy(), classes[proba.argmax(axis=1)])
