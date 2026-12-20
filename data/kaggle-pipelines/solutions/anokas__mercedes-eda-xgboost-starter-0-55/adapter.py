"""CES adapter: Kaggle kernel anokas/mercedes-eda-xgboost-starter-0-55 (E70, 04.11.2026).

mercedes-benz-greener-manufacturing: the time a car spends on the test bench. The
notebook's XGBoost starter re-expressed as a scikit-learn Pipeline; the notebook is not
executed. Cell numbers are those of mercedes-eda-xgboost-starter-0-55.ipynb.

  encode — cell 16: every column except ID and y, in the order of
           `list(set(columns) - set(['ID', 'y']))`; a column with more than two values on
           the training rows (the eight letter-coded X0–X8) becomes the sum of the
           character codes of its value (`sum(ord(digit) for digit in x)`), the same
           mapping on the test rows. The author's drop of single-valued columns is not
           in place (`x_train.drop(column, axis=1)` without assignment), so they stay; kept.
  model  — cell 17: xgb.train with objective reg:linear, eta 0.02, max_depth 4, up to
           1000 rounds, stopping after 50 rounds without a better R² (the author's feval,
           maximize=True) on a 20 % split of the rows it is trained on (random_state 4242,
           fixed by the author, kept); cell 18 predicts with Booster.predict, i.e. with
           every tree built, the 50 after the best one included.

Column order: a set of strings iterates in an order that changes with every Python
process (hash randomisation), and xgboost breaks a tie in gain by the column's place, which
the many identical binary columns of this competition make frequent. This is an unseeded
random step of the author; by 01.11 (a) it is seeded: here a permutation of the sorted
column names drawn with the run's model seed, in the original the same permutation with
fixed seeds (original-env/patches.md). xgboost's own seed (library default seed 0, replaced
by the run seed) changes nothing here: there is no row or column subsampling.

Not carried over: the EDA and plots (cells 1–14), the submission file (cell 18) and its head
(cell 19). Today's libraries (20.10/7): xgboost 3.4.1, pandas 3.0.6, the same env in which
the E71 check runs the original; xgboost 3 takes the watchlist as `evals=` and the metric as
`custom_metric=` (`feval` is gone), the same metric at the same place in the evaluation log.

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric R²
(the competition's), predictions are times.
"""

import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "anokas/mercedes-eda-xgboost-starter-0-55"
COMPETITION = "mercedes-benz-greener-manufacturing"
TASK = "regression"
TARGET = "y"
METRIC = "r2"
MSS_COLUMNS = ("X0", "X127", "X314")  # 20.10/4
# The booster's settings live inside the wrapper; mpfi moves them by name (PPS).
MODEL_PARAMS = ("max_depth", "eta")
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))


def _mapper(x: str) -> int:
    return sum([ord(digit) for digit in x])


class AuthorEncoding(BaseEstimator, TransformerMixin):
    """Cell 16: column order of the author's set (seeded, 01.11 a) and character-code sums."""

    def __init__(self, random_state: int = 0) -> None:
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorEncoding":
        usable = sorted(set(X.columns) - set(['ID', 'y']))
        self.columns_ = [str(c) for c in np.random.RandomState(self.random_state).permutation(usable)]
        self.categorical_ = [c for c in self.columns_ if len(np.unique(X[c])) > 2]
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = X[self.columns_].copy()
        for column in self.categorical_:
            out[column] = out[column].apply(_mapper)
        return out


def _xgb_r2_score(preds: np.ndarray, dtrain: xgb.DMatrix) -> tuple[str, float]:
    labels = dtrain.get_label()
    return 'r2', float(r2_score(labels, preds))


class AuthorXGB(RegressorMixin, BaseEstimator):
    """Cells 17–18: xgb.train stopping early on R² of a fixed 20 % split, predicting with every tree."""

    def __init__(self, eta: float = 0.02, max_depth: int = 4, num_boost_round: int = 1000,
                 early_stopping_rounds: int = 50, valid_seed: int = 4242,
                 random_state: int = 0) -> None:
        self.eta = eta
        self.max_depth = max_depth
        self.num_boost_round = num_boost_round
        self.early_stopping_rounds = early_stopping_rounds
        self.valid_seed = valid_seed
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y: Any) -> "AuthorXGB":
        x_train, x_valid, y_train, y_valid = train_test_split(
            X, np.asarray(y), test_size=0.2, random_state=self.valid_seed
        )
        d_train = xgb.DMatrix(x_train, label=y_train)
        d_valid = xgb.DMatrix(x_valid, label=y_valid)
        params = {'objective': 'reg:linear', 'eta': self.eta, 'max_depth': self.max_depth,
                  'seed': self.random_state, 'nthread': N_JOBS}
        watchlist = [(d_train, 'train'), (d_valid, 'valid')]
        self.booster_ = xgb.train(params, d_train, self.num_boost_round, evals=watchlist,
                                  early_stopping_rounds=self.early_stopping_rounds,
                                  custom_metric=_xgb_r2_score, maximize=True, verbose_eval=False)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return np.asarray(self.booster_.predict(xgb.DMatrix(X)))


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    return Pipeline([("encode", AuthorEncoding()), ("model", AuthorXGB())])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    train, held = frame.loc[~test], frame.loc[test]
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    pipeline.fit(train.drop(columns=[TARGET]), train[TARGET])
    predicted = pipeline.predict(held.drop(columns=[TARGET]))
    return RunResult(float(r2_score(held[TARGET], predicted)), held.index.to_numpy(), predicted)
