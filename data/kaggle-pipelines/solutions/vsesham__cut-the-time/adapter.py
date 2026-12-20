"""CES adapter: Kaggle kernel vsesham/cut-the-time (E70, 02.11.2026).

mercedes-benz-greener-manufacturing: the time a car spends on the test bench. The
notebook's submission model re-expressed as a scikit-learn Pipeline; the notebook is
not executed. Cell numbers are those of cut-the-time.ipynb.

  dummies   — X0–X8 as categories (cell 10), one-hot with pd.get_dummies on the
              training and the test rows apart (cell 14), ID and the target left out;
              test columns whose name holds "_bb" dropped, then both parts cut to the
              training columns that the test part also has, in the training order
              (cell 16). Like the author's two tables it sees every row at once: the
              training part first, the holdout after (`first_part` rows); the column set
              depends on the categories present in the holdout, as the author's on his
              test — vocabulary only, no target.
  variance  — VarianceThreshold(0.03) fitted on the training rows (cell 43).
  model     — Ridge(alpha 1.0) (cell 43).

The submission (cell 43, write_to_csv) is fitted on all training rows; that is what is
carried over. Not carried over: data summaries and missing-value checks (cells 5, 8),
count plots (cell 12), and the exploratory comparison of seven models after PCA, feature
agglomeration and the variance threshold on the author's 67/33 split (cells 16–42):
they print R² and feed nothing into the submission; the commented-out PCA,
agglomeration and forest in cell 43 are not used.

Nothing in it is random (the author's train_test_split only feeds the exploration), so
a change of model seed changes no prediction. pandas 3 gives bool dummies where the
author's pandas gave uint8; VarianceThreshold and Ridge read both as 0/1 floats.

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric R²
(the competition's), predictions are times.
"""

from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_selection import VarianceThreshold
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from sklearn.pipeline import Pipeline

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "vsesham/cut-the-time"
COMPETITION = "mercedes-benz-greener-manufacturing"
TASK = "regression"
TARGET = "y"
METRIC = "r2"
MSS_COLUMNS = ("X0", "X127", "X314")  # 20.10/4
SPLIT_SEED = kaggle.SPLIT_SEED
ID = "ID"
CATEGORICAL = ['X0', 'X1', 'X2', 'X3', 'X4', 'X5', 'X6', 'X8']


def _dummies(part: pd.DataFrame) -> pd.DataFrame:
    part = part.copy()
    for col in CATEGORICAL:
        part[col] = part[col].astype('category')
    return pd.get_dummies(part, columns=CATEGORICAL, prefix=CATEGORICAL).drop(columns=[ID])


class AuthorDummies(BaseEstimator, TransformerMixin):
    """Cells 10, 14, 16: each part one-hot on its own, cut to the columns both have."""

    def __init__(self, first_part: int = 0) -> None:
        self.first_part = first_part

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorDummies":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        cut = self.first_part or len(X)
        train_X = _dummies(X.iloc[:cut])
        if cut >= len(X):
            return train_X
        test_X = _dummies(X.iloc[cut:])
        test_X = test_X.drop(test_X.filter(like='_bb').columns, axis=1)
        matching_cols_list = train_X.columns.intersection(test_X.columns).tolist()
        return pd.concat([train_X[matching_cols_list], test_X[matching_cols_list]])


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
        ("dummies", AuthorDummies()),
        ("variance", VarianceThreshold(threshold=0.03)),
        ("model", Ridge(alpha=1.0)),
    ])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    train, held = frame.loc[~test], frame.loc[test]
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    pipeline.set_params(dummies__first_part=len(train))
    prepare, rest = pipeline[:1], pipeline[1:]
    features = prepare.fit_transform(pd.concat([train, held]).drop(columns=[TARGET]))
    rest.fit(features.iloc[:len(train)], train[TARGET].to_numpy())
    predicted = rest.predict(features.iloc[len(train):])
    return RunResult(float(r2_score(held[TARGET], predicted)), held.index.to_numpy(), predicted)
