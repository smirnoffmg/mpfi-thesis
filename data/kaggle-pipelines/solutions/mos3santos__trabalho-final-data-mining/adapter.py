"""CES adapter: Kaggle kernel mos3santos/trabalho-final-data-mining (E70, 01.11.2026).

costa-rican-household-poverty-prediction: the poverty level of a household, scored on
heads of household. The notebook's submitted model re-expressed as an imblearn
Pipeline; the notebook is not executed. Cell numbers are those of
trabalho-final-data-mining.ipynb, counted from 0.

  features   — imput_na (cell 4): v2a1, meaneduc and SQBmeaned filled with their
               median, v18q1 and rez_esc with -1; yes_no (cells 5–6): "yes"/"no" of
               edjefa and edjefe to 1/0 as int, of dependency as float; Id, idhogar and
               elimbasu5 dropped (cell 16). The author applies both functions to the
               table he is handling, the whole training table before his split (cell 6)
               and the test table on its own (cells 28–29), so the medians are those of
               the table the step transforms, training part or holdout.
  split      — train_test_split(test_size 0.2) of the training rows, people not
               households (cell 16); the fifth set aside only feeds the author's printed
               accuracy and confusion matrices (cells 24–27).
  oversample — RandomOverSampler(random_state 42) of the other four fifths (cell 17).
  model      — XGBClassifier(n_estimators 300, learning_rate 0.1, random_state 42),
               the library's defaults otherwise (cell 19); it predicts the submission
               (cell 32), trained on every person, not heads only.

The author's split has no seed, so his own runs differ; here it takes the run's model
seed, as do the sampler and the booster. Not carried over: the listing of input files
(cell 0), EDA, histograms and the target's share (cells 3, 7–15), the AdaBoost and
random forest the author fits beside it (cells 21, 23; cells 30–31 that would submit
them are commented out), accuracies and confusion matrices (cells 24–27), the
submission file (cell 33).

Behaviour on today's libraries (20.10/7), the same as the E71 check gives the original:
strings are object columns, as pandas read them in 2021; xgboost no longer encodes
labels itself (use_label_encoder), so Target 1–4 is fitted as 0–3 and shifted back,
which is what its encoder did.

Evaluation: the competition's holdout is a fifth of the households, whole (20.10/9);
macro F1 and predictions on its heads of household, as the competition scores them.
"""

import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from imblearn.over_sampling import RandomOverSampler
from imblearn.pipeline import Pipeline
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "mos3santos/trabalho-final-data-mining"
COMPETITION = "costa-rican-household-poverty-prediction"
TASK = "ordinal"
TARGET = "Target"
GROUP = "idhogar"
METRIC = "macro_f1"
MSS_COLUMNS = ("meaneduc", "SQBmeaned", "SQBdependency")  # 20.10/4, group key excluded
SPLIT_SEED = kaggle.SPLIT_SEED
AUTHOR_SEED = 42

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))
DROPPED = ["Id", "idhogar", "elimbasu5"]


def _imput_na(df: pd.DataFrame) -> pd.DataFrame:
    df['v2a1'] = df['v2a1'].fillna(df['v2a1'].median())
    df['v18q1'] = df['v18q1'].fillna(-1)
    df['rez_esc'] = df['rez_esc'].fillna(-1)
    df['meaneduc'] = df['meaneduc'].fillna(df['meaneduc'].median())
    df['SQBmeaned'] = df['SQBmeaned'].fillna(df['SQBmeaned'].median())
    return df


def _yes_no(df: pd.DataFrame, column: str, tipo: type) -> pd.DataFrame:
    df[column] = df[column].replace({'yes': 1, 'no': 0}).astype(tipo)
    return df


class AuthorFeatures(BaseEstimator, TransformerMixin):
    """Cells 4–6, 16 and 28–29: each table is filled from its own medians."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorFeatures":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.astype({c: object for c in X.columns if pd.api.types.is_string_dtype(X[c])})
        df = _imput_na(df.copy())
        df = _yes_no(df, 'edjefa', int)
        df = _yes_no(df, 'edjefe', int)
        df = _yes_no(df, 'dependency', float)
        return df.drop(columns=DROPPED)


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
        ("oversample", RandomOverSampler(random_state=AUTHOR_SEED)),
        ("model", XGBClassifier(n_estimators=300, learning_rate=0.1, random_state=AUTHOR_SEED,
                                n_jobs=N_JOBS)),
    ])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed, group=GROUP)
    train, held = frame.loc[~test], frame.loc[test]
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    X, y = train.drop(columns=[TARGET]), train[TARGET].to_numpy() - 1
    rest = held.drop(columns=[TARGET])
    steps = [step for _, step in pipeline.steps[:-1]]
    for step in steps:
        if not hasattr(step, "fit_resample"):
            X, rest = step.fit_transform(X, y), step.transform(rest)
    # The author's split comes after his features and before the sampler (cells 16–17).
    X, _, y, _ = train_test_split(X, y, test_size=0.2, random_state=model_seed)
    for step in steps:
        if hasattr(step, "fit_resample"):
            X, y = step.fit_resample(X, y)
    model = pipeline.steps[-1][1]
    model.fit(X, y)
    predicted = np.asarray(model.predict(rest)) + 1
    heads = (held['parentesco1'] == 1).to_numpy()
    metric = f1_score(held[TARGET].to_numpy()[heads], predicted[heads], average='macro')
    return RunResult(float(metric), held.index[heads].to_numpy(), predicted[heads])
