"""CES adapter: Kaggle kernel amankumar234/costa-rican-household-poverty-level-prediction (E70).

costa-rican-household-poverty-prediction: the poverty level of a household, scored on
heads of household. The notebook's model re-expressed as a scikit-learn Pipeline; the
notebook is not executed. Cell numbers are those of the .ipynb (counting from 0).

  features — the author's cleaning and features, applied to each part on its own as the
             author treats train and test apart: gaps filled backwards, then forwards in
             row order (cells 9, 13, 14); edjefe and edjefa "no"/"yes" → 0/1 and float
             (cell 19); dependency = sqrt(SQBdependency) (cell 27); Id and idhogar dropped
             (cell 31); the ratio features of cells 35–36, among them dependency rewritten
             as dependency_count / adult (division by zero gives inf or NaN, kept).
             Cell 36 builds the test part's dependency_count from `train_set['hogar_nin']`
             — the training frame's column, aligned by row number — so the holdout's row i
             takes hogar_nin of training row i; kept: fit stores the training part's
             hogar_nin by position, and on the training part itself this is its own column.
  model    — train_test_split of the training rows (a quarter held aside, random_state 42;
             cells 48–49) and, on the other three quarters, StackingClassifier with one
             estimator, LGBMClassifier(n_estimators 100, learning_rate 0.1, num_leaves 200,
             random_state 42), and the default final LogisticRegression on its 5-fold
             out-of-fold probabilities (cells 47, 50); the test prediction of cell 54.
             The model seed replaces both 42s.

Not carried over: the listing of input files (cell 0), shape and gap printouts (cells
4–8, 11–12, 15–18, 20–26, 28–29, 32–33, 38–42), the Bayesian search of LightGBM settings
(cells 44–46: it only prints its best score; the model of cell 47 is set by hand, with
num_leaves 200 outside the searched 30–80), the score on the quarter held aside and
prediction printouts (cells 51–53, 55–56, 58), the submission (cells 57, 59–60; the
author left to_csv commented out). Imports of xgboost, catboost and bayes_opt (cell 1)
serve nothing that is carried over.

Behaviour on today's libraries (20.10/7), the same as the E71 check gives the original:
pandas 3 has no fillna(method=...), so it is bfill()/ffill().

Evaluation: the competition's holdout is a fifth of the households, whole (20.10/9);
the model is fitted on every training row, as the author's; macro F1 and predictions on
the holdout's heads of household, as the competition scores them.
"""

import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.ensemble import StackingClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "amankumar234/costa-rican-household-poverty-level-prediction"
COMPETITION = "costa-rican-household-poverty-prediction"
TASK = "ordinal"
TARGET = "Target"
GROUP = "idhogar"
METRIC = "macro_f1"
MSS_COLUMNS = ("meaneduc", "SQBmeaned", "SQBdependency")  # 20.10/4, group key excluded
# The LightGBM inside the stack is built in fit; its settings are the wrapper's.
MODEL_PARAMS = ("num_leaves", "n_estimators")
SPLIT_SEED = kaggle.SPLIT_SEED
AUTHOR_SEED = 42

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))


def _ratios(df: pd.DataFrame, train_hogar_nin: pd.Series) -> None:
    df['rent_per_adult'] = df['v2a1']/df['hogar_adul']
    df['rent_per_person'] = df['v2a1']/df['hhsize']

    df['overcrowding_room_and_bedroom'] = (df['hacdor'] + df['hacapo'])/2

    df['no_appliances'] = df['refrig'] + df['computer'] + df['television']

    df['r4h1_percent_in_male'] = df['r4h1'] / df['r4h3']
    df['r4m1_percent_in_female'] = df['r4m1'] / df['r4m3']
    df['r4h1_percent_in_total'] = df['r4h1'] / df['hhsize']
    df['r4m1_percent_in_total'] = df['r4m1'] / df['hhsize']
    df['r4t1_percent_in_total'] = df['r4t1'] / df['hhsize']

    df['adult'] = df['hogar_adul'] - df['hogar_mayor']
    df['dependency_count'] = train_hogar_nin + df['hogar_mayor']
    df['dependency'] = df['dependency_count'] / df['adult']
    df['child_percent'] = df['hogar_nin']/df['hogar_total']
    df['elder_percent'] = df['hogar_mayor']/df['hogar_total']
    df['adult_percent'] = df['hogar_adul']/df['hogar_total']

    df['rent_per_bedroom'] = df['v2a1']/df['bedrooms']
    df['adults_per_bedroom'] = df['adult']/df['bedrooms']
    df['child_per_bedroom'] = df['hogar_nin']/df['bedrooms']
    df['male_per_bedroom'] = df['r4h3']/df['bedrooms']

    df['female_per_bedroom'] = df['r4m3']/df['bedrooms']
    df['bedrooms_per_person_household'] = df['hhsize']/df['bedrooms']

    df['tablet_per_person_household'] = df['v18q1']/df['hhsize']
    df['phone_per_person_household'] = df['qmobilephone']/df['hhsize']

    df['age_12_19'] = df['hogar_nin'] - df['r4t1']

    df['rent_per_room'] = df['v2a1']/df['rooms']
    df['bedroom_per_room'] = df['bedrooms']/df['rooms']
    df['elder_per_room'] = df['hogar_mayor']/df['rooms']
    df['adults_per_room'] = df['adult']/df['rooms']
    df['child_per_room'] = df['hogar_nin']/df['rooms']
    df['male_per_room'] = df['r4h3']/df['rooms']
    df['female_per_room'] = df['r4m3']/df['rooms']
    df['room_per_person_household'] = df['hhsize']/df['rooms']
    df['escolari_age'] = df['escolari']/df['age']

    df['rez_esc_escolari'] = df['rez_esc']/df['escolari']
    df['rez_esc_r4t1'] = df['rez_esc']/df['r4t1']
    df['rez_esc_r4t2'] = df['rez_esc']/df['r4t2']
    df['rez_esc_r4t3'] = df['rez_esc']/df['r4t3']
    df['rez_esc_age'] = df['rez_esc']/df['age']


class AuthorFeatures(BaseEstimator, TransformerMixin):
    """Cells 9–36 on one part; hogar_nin of the training part is kept by row number."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorFeatures":
        self.train_hogar_nin_ = X['hogar_nin'].to_numpy()
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.bfill().ffill()
        df['edjefe'] = df['edjefe'].replace({'no': 0, 'yes': 1}).astype(float)
        df['edjefa'] = df['edjefa'].replace({'no': 0, 'yes': 1}).astype(float)
        df['dependency'] = np.sqrt(df['SQBdependency'])
        df = df.drop(['Id', 'idhogar'], axis=1)
        train_hogar_nin = np.full(len(df), np.nan)
        n = min(len(df), len(self.train_hogar_nin_))
        train_hogar_nin[:n] = self.train_hogar_nin_[:n]
        _ratios(df, pd.Series(train_hogar_nin, index=df.index))
        return df


class SplitStacking(ClassifierMixin, BaseEstimator):
    """Cells 47–50: the stack is fitted on three quarters of the rows it is given."""

    def __init__(self, n_estimators: int = 100, learning_rate: float = 0.1,
                 num_leaves: int = 200, test_size: float = 0.25,
                 random_state: int = AUTHOR_SEED) -> None:
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.num_leaves = num_leaves
        self.test_size = test_size
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y: Any) -> "SplitStacking":
        x_train, _, y_train, _ = train_test_split(
            X, y, test_size=self.test_size, random_state=self.random_state
        )
        lgbm = LGBMClassifier(n_estimators=self.n_estimators, learning_rate=self.learning_rate,
                              random_state=self.random_state, num_leaves=self.num_leaves,
                              n_jobs=N_JOBS)
        self.stack_ = StackingClassifier(estimators=[('Lgbm', lgbm)])
        self.stack_.fit(x_train, y_train)
        self.classes_ = self.stack_.classes_
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return self.stack_.predict_proba(X)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.stack_.predict(X)


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    return Pipeline([("features", AuthorFeatures()), ("model", SplitStacking())])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed, group=GROUP)
    train, held = frame.loc[~test], frame.loc[test]
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    pipeline.fit(train.drop(columns=[TARGET]), train[TARGET])
    # Every holdout row goes through the features: gap filling and the training hogar_nin
    # depend on row positions within the part, as in the author's test frame.
    heads = (held['parentesco1'] == 1).to_numpy()
    predicted = pipeline.predict(held.drop(columns=[TARGET]))[heads]
    metric = f1_score(held[TARGET].to_numpy()[heads], predicted, average='macro')
    return RunResult(float(metric), held.index[heads].to_numpy(), np.asarray(predicted))
