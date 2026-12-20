"""CES adapter: Kaggle kernel yy1252450987/animal-ml (E70, 01.11.2026).

shelter-animal-outcomes: what became of an animal leaving the Austin shelter (adoption,
death, euthanasia, return to owner, transfer). The notebook's submission model
re-expressed as a scikit-learn Pipeline; the notebook is not executed. Cell numbers are
those of animal-ml.ipynb.

  features — the author's feature code, kept as written (cells 1, 5–14): AnimalID
             dropped (cell 1; OutcomeSubtype is not in the competition frame, 20.10/2
             and E65); HasName (cell 5); days since 2013-01-01 and the part of the day
             (cell 6); AnimalType Dog 0, Cat 1 (cell 7); SexuponOutcome gaps filled with
             its mode, Sex and IsIntact codes (cell 8); AgeuponOutcome gaps filled with
             its mode and turned into days, a year counted as 12·52·7 days (cell 9);
             IsMix and the last word of the first breed after strip(' Mix') (cell 10);
             IsPure and the first word of the first colour (cell 11); one-hot part of
             the day, breed and colour, min-max scaling of the days and the age (cell
             12); the eight columns of cell 13 followed by the dummies, as a float
             matrix (cell 14). Like the author's train/test concatenation (cell 1), it
             is fitted on every row at once: the training part first, the holdout after,
             so the modes, the minima and maxima and the dummy columns come from both.
  model    — GradientBoostingClassifier() with the library's defaults, fitted on the
             whole training table (cell 27), classes coded Adoption 0 … Transfer 4
             (cell 13), the submission being its probabilities (cell 28).

Kept as written: in cell 6 the first mask `(interval>=0) & (interval)<6` compares the
result of `&` with 6, so it is true on every row and every row's part of the day is 0
(pandas then and now casts the float operand of `&` to bool); DateTime_mmae is one
constant dummy column. The author draws no seed for the boosting; with subsample 1 and
every feature its trees still break ties between equal splits by a random
permutation of the features; the run's model seed is set as random_state (decision
01.11 (a)).

Not carried over: the imports and info() of cells 0, 2–4; the 70/30 split and the ten
classifiers compared on it (cells 15–26), which the submission does not use; the
submission file (cell 28).

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
multiclass log loss (the competition's), predictions are the classes of highest
probability.
"""

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import log_loss
from sklearn.pipeline import Pipeline

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "yy1252450987/animal-ml"
COMPETITION = "shelter-animal-outcomes"
TASK = "multiclass"
TARGET = "OutcomeType"
METRIC = "mlogloss"
MSS_COLUMNS = ("DateTime", "Name", "SexuponOutcome")  # 20.10/4
SPLIT_SEED = kaggle.SPLIT_SEED

CODES = {'Adoption': 0, 'Died': 1, 'Euthanasia': 2, 'Return_to_owner': 3, 'Transfer': 4}
LABELS = np.array(sorted(CODES, key=CODES.__getitem__))


def _convert(x: Any) -> int:
    a = str(x).split(' ')[0]
    b = str(x).split(' ')[-1]
    if 'year' in str(b):
        return int(a) * 12 * 52 * 7
    elif 'month' in str(b):
        return int(a) * 4 * 7
    elif 'week' in str(b):
        return int(a) * 7
    else:
        return int(a)


def author_features(X: pd.DataFrame) -> pd.DataFrame:
    combine_df = X.drop(['AnimalID'], axis=1)
    combine_df['HasName'] = combine_df['Name'].notnull().astype(int)
    interval = pd.to_datetime(combine_df['DateTime']) - pd.to_datetime('2013-01-01')
    combine_df['DateTime_day'] = interval / np.timedelta64(1, 'D')
    interval = ((interval / np.timedelta64(1, 'D')) % 1 * 24)
    interval[(interval >= 0) & (interval) < 6] = 0  # true on every row: & before <
    interval[(interval >= 6) & (interval < 12)] = 1
    interval[(interval >= 12) & (interval < 18)] = 2
    interval[(interval >= 18) & (interval < 22)] = 3
    interval[(interval >= 22) & (interval < 24)] = 0
    combine_df['DateTime_mmae'] = interval
    combine_df['AnimalType'] = combine_df['AnimalType'].map({'Dog': 0, 'Cat': 1})
    combine_df['SexuponOutcome'] = combine_df['SexuponOutcome'].fillna(combine_df['SexuponOutcome'].mode()[0])
    combine_df['Sex'] = combine_df['SexuponOutcome'].map(
        {'Intact Female': 0, 'Spayed Female': 0, 'Intact Male': 1, 'Neutered Male': 1, 'Unknown': 2})
    combine_df['IsIntact'] = combine_df['SexuponOutcome'].map(
        {'Intact Female': 0, 'Intact Male': 0, 'Neutered Male': 1, 'Spayed Female': 1, 'Unknown': 2})
    combine_df['AgeuponOutcome'] = combine_df['AgeuponOutcome'].fillna(combine_df['AgeuponOutcome'].mode()[0])
    combine_df['AgeuponOutcome'] = combine_df['AgeuponOutcome'].map(_convert)
    combine_df['IsMix'] = combine_df['Breed'].map(lambda x: 'Mix' in x).astype(int)
    combine_df['Breed'] = combine_df['Breed'].map(lambda x: x.strip(' Mix').split('/')[0].split(' ')[-1])
    combine_df['IsPure'] = combine_df['Color'].map(lambda x: '/' not in x).astype(int)
    combine_df['Color'] = combine_df['Color'].map(lambda x: x.split('/')[0].split(' ')[0])
    dummies_mmae = pd.get_dummies(combine_df['DateTime_mmae'], prefix='DateTime_mmae')
    dummies_breed = pd.get_dummies(combine_df['Breed'], prefix='Breed')
    dummies_color = pd.get_dummies(combine_df['Color'], prefix='Color')
    for column in ('DateTime_day', 'AgeuponOutcome'):
        values = combine_df[column]
        combine_df[column] = (values - values.min()) / (values.max() - values.min())
    out = combine_df[['HasName', 'DateTime_day', 'AnimalType', 'AgeuponOutcome', 'Sex', 'IsIntact',
                      'IsMix', 'IsPure']]
    return pd.concat([out, dummies_breed, dummies_color, dummies_mmae], axis=1).astype(float)


class AllRowsFeatures(BaseEstimator, TransformerMixin):
    """Cells 1, 5–14 over train and test together: every row it is given."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AllRowsFeatures":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return author_features(X)


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    return Pipeline([("features", AllRowsFeatures()), ("model", GradientBoostingClassifier())])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    train, held = frame.loc[~test], frame.loc[test]
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    prepare, model = pipeline[:-1], pipeline.steps[-1][1]
    features = prepare.fit_transform(pd.concat([train, held]).drop(columns=[TARGET]))
    fit_rows, held_rows = features.iloc[:len(train)], features.iloc[len(train):]
    model.fit(fit_rows, train[TARGET].map(CODES).to_numpy())
    probabilities = model.predict_proba(held_rows)
    metric = log_loss(held[TARGET].map(CODES).to_numpy(), probabilities, labels=model.classes_)
    return RunResult(float(metric), held.index.to_numpy(), LABELS[model.classes_[probabilities.argmax(axis=1)]])
