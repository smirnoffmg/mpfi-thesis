"""CES adapter: Kaggle kernel waready/trabajoencargado1 (E70, 05.11.2026).

shelter-animal-outcomes: the outcome of an animal leaving the shelter (Adoption, Died,
Euthanasia, Return_to_owner, Transfer). The notebook's random forest re-expressed as a
scikit-learn Pipeline; the notebook is not executed. The notebook has one code cell
(cell 0); line numbers are lines of that cell.

  features — the author's preprocessing (lines 25–67), fitted on the training part as
             the author fits it on train and applied to the holdout as lines 109–124
             apply it to test: columns DateTime, AnimalType, Breed, Color,
             SexuponOutcome, AgeuponOutcome (line 25); missing sex and age become
             'Unknown' (lines 31–32); age as days, 0 for 'Unknown' or unparsed
             (lines 35–53); AnimalType and SexuponOutcome label encoded (lines 56–60,
             113–114; unseen values raise, as the author's transform does); Breed and
             Color one-hot by pd.get_dummies (lines 63, 115), the holdout's dummies aligned
             to the training columns, missing ones 0 (lines 118–121); AnimalType,
             SexuponOutcome and AgeuponOutcome standardised (lines 66–67, 124); DateTime
             dropped (line 95).
  model    — RandomForestClassifier, 100 trees, max_depth None (lines 99–100), fitted on
             80 % of the rows it is given: train_test_split test_size 0.2, random_state 42,
             as the author fixed it (line 96); the run's seed is the forest's
             random_state (author: 0).

Not carried over: the KMeans and SpectralClustering columns (lines 70–74), dropped
before the split (line 96) and so never seen by the model; PCA and t-SNE (lines 77–81)
and the plots (lines 84–92), which feed only the plots; train and validation accuracy
prints (lines 103–106); the submission file (lines 130–132): the author computes
`predictions` (line 127) but leaves the line that would put them into the submission
commented out (02.11 d: a model; its labels are what is transferred).

Behaviour on today's libraries (20.10/7): under pandas 3 Copy-on-Write
`X['SexuponOutcome'].fillna('Unknown', inplace=True)` on a selected column does
nothing; the author's pandas filled it, so the fill is assigned back here and in the
original (patches.md). Forests fit on CES_N_JOBS threads and predict on one
(`ces_runner.adapter.predict_forests_on_one_thread`).

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
multiclass log loss on the forest's probabilities (the author's predict() labels go to
a probability metric as probabilities), predictions are the predicted classes.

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
from sklearn.preprocessing import LabelEncoder, StandardScaler

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "waready/trabajoencargado1"
COMPETITION = "shelter-animal-outcomes"
TASK = "multiclass"
TARGET = "OutcomeType"
METRIC = "mlogloss"
MSS_COLUMNS = ("DateTime", "Name", "SexuponOutcome")  # 20.10/4
# The forest sits inside the wrapper that holds out the author's 20 %.
MODEL_PARAMS = ("model__n_estimators", "model__max_depth")
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))
ATRSEL = ['DateTime', "AnimalType", 'Breed', 'Color', "SexuponOutcome", "AgeuponOutcome"]
SCALED = ['AnimalType', 'SexuponOutcome', 'AgeuponOutcome']


def age_to_days(age_str: Any) -> int:
    if pd.isnull(age_str) or age_str == 'Unknown':
        return 0
    try:
        number, unit = age_str.split()
        number = int(number)
        if 'day' in unit:
            return number
        elif 'week' in unit:
            return number * 7
        elif 'month' in unit:
            return number * 30
        elif 'year' in unit:
            return number * 365
    except Exception:
        return 0
    return 0


def _clean(X: pd.DataFrame) -> pd.DataFrame:
    X = X[ATRSEL].copy()
    X['SexuponOutcome'] = X['SexuponOutcome'].fillna('Unknown')
    X['AgeuponOutcome'] = X['AgeuponOutcome'].fillna('Unknown')
    X['AgeuponOutcome'] = X['AgeuponOutcome'].apply(age_to_days)
    return X


class AuthorFeatures(BaseEstimator, TransformerMixin):
    """Lines 25–67 fitted on the training part; lines 109–124 for any rows."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorFeatures":
        X = _clean(X)
        self.le_animal_type_ = LabelEncoder().fit(X['AnimalType'])
        self.le_sex_ = LabelEncoder().fit(X['SexuponOutcome'])
        X['AnimalType'] = self.le_animal_type_.transform(X['AnimalType'])
        X['SexuponOutcome'] = self.le_sex_.transform(X['SexuponOutcome'])
        X = pd.get_dummies(X, columns=['Breed', 'Color'])
        self.scaler_ = StandardScaler().fit(X[SCALED])
        self.columns_ = X.drop(columns=['DateTime']).columns
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = _clean(X)
        X['AnimalType'] = self.le_animal_type_.transform(X['AnimalType'])
        X['SexuponOutcome'] = self.le_sex_.transform(X['SexuponOutcome'])
        X = pd.get_dummies(X, columns=['Breed', 'Color'])
        missing = self.columns_.difference(X.columns)
        X = pd.concat([X, pd.DataFrame(0, index=X.index, columns=missing)], axis=1)[self.columns_]
        X[SCALED] = self.scaler_.transform(X[SCALED])
        return X


class HeldOutForest(ClassifierMixin, BaseEstimator):
    """Lines 96–100: the forest fitted on 80 % of its rows (split random_state 42)."""

    def __init__(self, n_estimators: int = 100, max_depth: int | None = None,
                 split_seed: int = 42, random_state: int = 0) -> None:
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.split_seed = split_seed
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y: Any) -> "HeldOutForest":
        X_train, _, y_train, _ = train_test_split(X, y, test_size=0.2, random_state=self.split_seed)
        self.forest_ = RandomForestClassifier(n_estimators=self.n_estimators, max_depth=self.max_depth,
                                              random_state=self.random_state, n_jobs=N_JOBS)
        self.forest_.fit(X_train, y_train)
        self.classes_ = self.forest_.classes_
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return self.forest_.predict_proba(X)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.forest_.predict(X)


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    return Pipeline([("features", AuthorFeatures()), ("model", HeldOutForest())])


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
        float(metric), frame.index[test].to_numpy(),
        classes[probabilities.argmax(axis=1)].astype(str),  # not object: np.load refuses pickles
    )
