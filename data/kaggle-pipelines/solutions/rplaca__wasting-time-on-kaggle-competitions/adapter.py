"""CES adapter: Kaggle kernel rplaca/wasting-time-on-kaggle-competitions (E70, 05.11.2026).

shelter-animal-outcomes: the outcome of an animal leaving the Austin shelter (five
classes), scored by multi-class log loss on the submitted per-row probabilities. The
notebook's model re-expressed as a scikit-learn Pipeline; the notebook is not executed.
Cell numbers are those of wasting-time-on-kaggle-competitions.ipynb.

  features — the author's feature code, kept as written: AgeuponOutcome in weeks, a
             missing age -1 (cell 3); the count of each name over test and train rows
             together, a missing name 99999 (cell 5); Name, AnimalType, SexuponOutcome,
             Breed and Color as codes in the order of first appearance, each part
             encoded on its own (cell 6, the author's TODO in cell 7 says so), so a code
             means another value in the holdout than in training; DateTime split into
             year, month, day, hour and minute (cell 8). Only the training table is put
             into the column order of cell 10; the test table keeps the order its
             columns were made in (age, name count, name, animal type, sex, ...), and the
             model takes both by position (cells 14, 18), so the first five test columns
             reach the model under other features' places. Kept as written (05.11 r).
             Like the author's two tables, it is fitted on every row at once: the
             training part first, the holdout after (`first_part` rows).
  model    — AdaBoostClassifier(DecisionTreeClassifier(max_depth=2), n_estimators=100,
             learning_rate=0.1) refitted on the whole training part (cells 14, 18); the
             target is coded in the order of first appearance in training (cell 6).
  submission — cell 18 names its probability columns Adoption, Died, Euthanasia,
             Return_to_owner, Transfer, but column i holds the class coded i, i.e.
             Return_to_owner, Euthanasia, Adoption, Transfer, Died in our training part;
             the log loss scores the columns by the names the submission gives them, as
             Kaggle does (05.11 r). The predictions returned for churn are the name of the
             largest submitted column per row.

The author seeds neither the boosting nor its trees; the run's model seed goes to the
AdaBoost random_state (01.11 a). Today's scikit-learn has only the SAMME algorithm, the
author's had SAMME.R as default: library drift (20.10/7), the E71 original runs in the
same environment. Not carried over: info prints (cells 1, 5, 10), the 80/20 validation
fit and its log loss (cells 12–16), which feed only printed numbers, and the
submission file.

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
mlogloss of the submitted probabilities.

Data: the competition's training frame as check-data built it (E65), cached as
<data_dir>/frame.parquet on first load (sha256
1291568e3b3dc0e9f256b888f67528547b6ddc2a2a2092cfdf0cb726d291acf1, 26729 rows).
"""

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import AdaBoostClassifier
from sklearn.metrics import log_loss
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "rplaca/wasting-time-on-kaggle-competitions"
COMPETITION = "shelter-animal-outcomes"
TASK = "multiclass"
TARGET = "OutcomeType"
METRIC = "mlogloss"
MSS_COLUMNS = ("DateTime", "Name", "SexuponOutcome")  # 20.10/4
SPLIT_SEED = kaggle.SPLIT_SEED

TRAIN_ORDER = ['_Name', '_NameFreq', '_AnimalType', '_SexuponOutcome', '_AgeuponOutcome',
               '_Breed', '_Color', 'Year', 'Month', 'Day', 'Hour', 'Minute']
SUBMISSION = ['Adoption', 'Died', 'Euthanasia', 'Return_to_owner', 'Transfer']


def _age_in_weeks(df: pd.DataFrame) -> pd.DataFrame:
    result: dict[Any, float] = {}
    for k in df['AgeuponOutcome'].unique():
        if type(k) != type(""):
            result[k] = -1
        else:
            v1, v2 = k.split()
            if v2 in ["year", "years"]:
                result[k] = int(v1) * 52
            elif v2 in ["month", "months"]:
                result[k] = int(v1) * 4.5
            elif v2 in ["week", "weeks"]:
                result[k] = int(v1)
            elif v2 in ["day", "days"]:
                result[k] = int(v1) / 7
    df['_AgeuponOutcome'] = df['AgeuponOutcome'].map(result).astype(float)
    return df.drop('AgeuponOutcome', axis=1)


def _codes(df: pd.DataFrame) -> pd.DataFrame:
    for col in ['Name', 'AnimalType', 'SexuponOutcome', 'Breed', 'Color']:
        if col in df.columns:
            values = df[col].unique()
            df['_' + col] = df[col].map(dict(zip(values, range(len(values))))).astype(int)
            df = df.drop(col, axis=1)
    return df


def _date_parts(df: pd.DataFrame) -> pd.DataFrame:
    for name, start, stop in [('Year', 0, 4), ('Month', 5, 7), ('Day', 8, 10),
                              ('Hour', 11, 13), ('Minute', 14, 16)]:
        df[name] = df['DateTime'].map(lambda dt, a=start, b=stop: int(dt[a:b]))
    return df.drop(['DateTime'], axis=1)


class AuthorFeatures(BaseEstimator, TransformerMixin):
    """Cells 3–10 over every row; columns by position, as the model sees them."""

    def __init__(self, first_part: int = 0) -> None:
        self.first_part = first_part

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorFeatures":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        cut = self.first_part or len(X)
        parts = [_age_in_weeks(X.iloc[:cut].copy()), _age_in_weeks(X.iloc[cut:].copy())]
        counts = dict(pd.concat([parts[1]['Name'], parts[0]['Name']]).value_counts())
        for part in parts:
            part['_NameFreq'] = part['Name'].map(counts).fillna(99999)
        train, test = (_date_parts(_codes(part)) for part in parts)
        train_values = train.reindex(columns=TRAIN_ORDER).to_numpy(dtype=float)
        test_values = test.to_numpy()[:, 1:].astype(float)
        index = X.index[:len(train_values) + len(test_values)]
        return pd.DataFrame(np.vstack([train_values, test_values]), columns=TRAIN_ORDER, index=index)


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
        ("model", AdaBoostClassifier(DecisionTreeClassifier(max_depth=2), n_estimators=100,
                                     learning_rate=0.1, random_state=0)),
    ])


def probabilities(
    pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int
) -> tuple[pd.DataFrame, np.ndarray]:
    """The holdout and the submitted probabilities, columns in the order of SUBMISSION."""
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    train, held = frame.loc[~test], frame.loc[test]
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    if "features" in pipeline.named_steps:
        pipeline.set_params(features__first_part=len(train))
    prepare, model = pipeline[:-1], pipeline.steps[-1][1]
    features = prepare.fit_transform(pd.concat([train, held]).drop(columns=[TARGET]))
    fit_rows, held_rows = features.iloc[:len(train)], features.iloc[len(train):]
    outcomes = train[TARGET].unique()
    y = train[TARGET].map(dict(zip(outcomes, range(len(outcomes))))).astype(int).to_numpy()
    model.fit(fit_rows.to_numpy(), y)
    return held, model.predict_proba(held_rows.to_numpy())


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    held, proba = probabilities(pipeline, frame, model_seed, split_seed)
    metric = log_loss(held[TARGET].to_numpy(dtype=str), proba, labels=SUBMISSION)
    predicted = np.asarray(SUBMISSION, dtype=str)[proba.argmax(axis=1)]
    return RunResult(float(metric), held.index.to_numpy(), predicted)
