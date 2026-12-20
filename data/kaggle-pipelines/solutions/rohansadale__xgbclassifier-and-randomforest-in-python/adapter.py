"""CES adapter: Kaggle kernel rohansadale/xgbclassifier-and-randomforest-in-python (E70, 06.11.2026).

shelter-animal-outcomes: the outcome of an animal leaving the Austin shelter (five
classes), scored by multiclass log loss. The notebook's last submission, the
XGBClassifier of cell 9 (21.10/1), re-expressed as a scikit-learn Pipeline; the notebook
is not executed. Cell numbers are those of the .ipynb.

  features — cells 3–4, the author's code as written, over the training part and the
             holdout together, as cell 1 appends test to train: age in days from
             AgeuponOutcome ("N years/months/weeks"; "days" is not handled and becomes a
             gap), gaps filled by the mean age of all rows; SexuponOutcome's one gap
             set to 'Neutered Male'; HasName, IsMix; SexuponOutcome split into
             Sterilized and Sex; year, month, weekday and hour of DateTime (strict
             '%Y-%m-%d %H:%M:%S'); the first breed and the first word of the first
             colour, label encoded over all rows; Multiple_Breeds, Multiple_Colors;
             dummies of Sterilized, Sex and AnimalType; text columns dropped.
  rows     — cell 5 cuts the joined table at typed row numbers (0:26728 and
             26729:38185, the Kaggle train and test sizes); here at the training part's
             length (02.11 e: the typed numbers would put the holdout into train_x).
  model    — cell 6 keeps 70 % of the training part (train_test_split, test_size 0.3,
             random_state 0, fixed by the author) and cell 9 fits XGBClassifier on it:
             learning_rate 0.05, 500 trees, max_depth 5, min_child_weight 1, gamma 0,
             subsample 0.8, colsample_bytree 0.8, multi:softprob, scale_pos_weight 1,
             seed 27 (the run's seed here; 27 replays the author), nthread 4 (CES_N_JOBS).

Not carried over: the gap count (cell 2), the random-forest grid search and the random
forest with its submission (cells 7–8; 21.10/1 takes the last submission, cell 9), the
accuracy on the 30 % split (cell 9 prints it), the submission file.

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
mlogloss of the class probabilities; predictions are the argmax class codes (0–4, in the
order Adoption, Died, Euthanasia, Return_to_owner, Transfer).

Data: the competition's training frame as check-data built it (E65; OutcomeSubtype is a
training-only column, 12.10/12, and not in it), cached as <data_dir>/frame.parquet.
"""

import os
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.metrics import log_loss
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder
from xgboost.sklearn import XGBClassifier

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "rohansadale/xgbclassifier-and-randomforest-in-python"
COMPETITION = "shelter-animal-outcomes"
TASK = "multiclass"
TARGET = "OutcomeType"
METRIC = "mlogloss"
MSS_COLUMNS = ("DateTime", "Name", "SexuponOutcome")  # 20.10/4
MODEL_PARAMS = ("model__max_depth", "model__n_estimators")
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))


def calculate_age(x: Any) -> Any:
    if pd.isnull(x):
        return x
    num = int(x.split(' ')[0])
    if 'year' in x:
        return num * 365
    elif 'month' in x:
        return num * 30
    elif 'week' in x:
        return num * 7


def has_name(x: Any) -> int:
    if pd.isnull(x):
        return 0
    return 1


def is_mix(x: str) -> int:
    if 'Mix' in x:
        return 1
    return 0


class AuthorFeatures(BaseEstimator, TransformerMixin):
    """Cell 4 over every row it is given (training part and holdout joined, as cell 1)."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorFeatures":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        dataset = X.drop(columns=['AnimalID']).reset_index(drop=True)
        dataset['AgeuponOutcome'] = dataset['AgeuponOutcome'].apply(lambda x: calculate_age(x))
        dataset['AgeuponOutcome'] = dataset['AgeuponOutcome'].fillna(dataset['AgeuponOutcome'].dropna().mean())
        dataset['SexuponOutcome'] = dataset['SexuponOutcome'].fillna('Neutered Male')
        dataset['HasName'] = dataset['Name'].apply(has_name)
        dataset['IsMix'] = dataset['Breed'].apply(is_mix)
        sex = dataset['SexuponOutcome'].str.split(' ', expand=True)
        dataset['Sterilized'] = sex[0]
        dataset['Sterilized'] = dataset['Sterilized'].fillna('Unknown')
        dataset['Sex'] = sex[1]
        dataset['Sex'] = dataset['Sex'].fillna('Unknown')
        dates = dataset['DateTime'].apply(lambda x: datetime.strptime(x, '%Y-%m-%d %H:%M:%S'))
        dataset['Year'] = dates.apply(lambda x: x.year)
        dataset['Month'] = dates.apply(lambda x: x.month)
        dataset['Day'] = dates.apply(lambda x: x.weekday())
        dataset['Hour'] = dates.apply(lambda x: x.hour)
        dataset['Breed_New'] = dataset['Breed'].apply(lambda x: x.split(' Mix')[0])
        breeds = dataset['Breed_New'].apply(lambda x: x.split('/'))
        dataset['Breed_1'] = breeds.apply(lambda x: x[0])
        dataset['Multiple_Breeds'] = dataset['Breed'].apply(lambda x: 1 if '/' in x else 0)
        colors = dataset['Color'].apply(lambda x: x.split('/'))
        dataset['Color_1'] = colors.apply(lambda x: x[0].split(' ')[0])
        dataset['Multiple_Colors'] = dataset['Color'].apply(lambda x: 1 if '/' in x else 0)
        enc = LabelEncoder()
        dataset['Color_1'] = enc.fit_transform(dataset['Color_1'])
        dataset['Breed_1'] = enc.fit_transform(dataset['Breed_1'])
        dataset = pd.get_dummies(dataset, columns=['Sterilized', 'Sex', 'AnimalType'])
        drop_columns = ['Name', 'DateTime', 'SexuponOutcome', 'Breed', 'Color', 'Breed_New']
        return dataset.drop(drop_columns, axis=1)


class SplitXGB(ClassifierMixin, BaseEstimator):
    """Cells 6 and 9: XGBClassifier fitted on the author's fixed 70 % of the rows given."""

    def __init__(self, random_state: int = 0, max_depth: int = 5, n_estimators: int = 500,
                 split_seed: int = 0) -> None:
        self.random_state = random_state
        self.max_depth = max_depth
        self.n_estimators = n_estimators
        self.split_seed = split_seed

    def fit(self, X: pd.DataFrame, y: Any) -> "SplitXGB":
        X_train, _, y_train, _ = train_test_split(X.values, np.asarray(y), test_size=0.3,
                                                  random_state=self.split_seed)
        self.model_ = XGBClassifier(learning_rate=0.05, n_estimators=self.n_estimators,
                                    max_depth=self.max_depth, min_child_weight=1, gamma=0,
                                    subsample=0.8, colsample_bytree=0.8,
                                    objective='multi:softprob', nthread=N_JOBS,
                                    scale_pos_weight=1, seed=self.random_state).fit(X_train, y_train)
        self.classes_ = self.model_.classes_
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return self.model_.predict_proba(X.values)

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
    return Pipeline([("features", AuthorFeatures()), ("model", SplitXGB())])


def probabilities(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int,
                  split_seed: int) -> tuple[pd.DataFrame, np.ndarray]:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    train, held = frame.loc[~test], frame.loc[test]
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    prepare, model = pipeline[:-1], pipeline.steps[-1][1]
    features = prepare.fit_transform(pd.concat([train, held]).drop(columns=[TARGET]))
    train_y = LabelEncoder().fit_transform(train[TARGET])
    model.fit(features.iloc[:len(train)], train_y)
    return held, model.predict_proba(features.iloc[len(train):])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    held, proba = probabilities(pipeline, frame, model_seed, split_seed)
    truth = LabelEncoder().fit(frame[TARGET]).transform(held[TARGET])
    metric = log_loss(truth, proba, labels=np.arange(proba.shape[1]))
    return RunResult(float(metric), held.index.to_numpy(), proba.argmax(axis=1))
