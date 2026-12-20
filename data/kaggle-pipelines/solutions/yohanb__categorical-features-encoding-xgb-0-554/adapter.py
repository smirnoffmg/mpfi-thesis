"""CES adapter: Kaggle kernel yohanb/categorical-features-encoding-xgb-0-554 (E70, 04.11.2026).

mercedes-benz-greener-manufacturing: the time a car spends on the test bench. The
notebook's XGBoost model re-expressed as a scikit-learn Pipeline; the notebook is not
executed. Cell numbers are those of categorical-features-encoding-xgb-0-554.ipynb.

  encode — on the training rows (cell 3): the text columns, the columns equal to an
           earlier one (the later of each pair) and the columns with one value are
           found; every text column gets a rank column `<c>_new`, the rank of its label
           among the labels sorted by their mean target on the training rows, a label
           unseen in training int(n/2) for n training labels (cell 8); the text,
           duplicate and constant columns, ID and the target are dropped, the rank
           columns follow the rest in the order of cat_cols (cells 6, 10). The ranks are
           target-derived from the training part only (02.11 c).
  model  — the native XGBoost API as the author calls it (cell 12): reg:linear on the
           log of the target, eta 0.005, max_depth 3, subsample 0.95, colsample_bytree
           0.6, base_score log of the training mean, rmse plus the author's R² metric;
           xgb.cv with 3 folds, up to 2000 rounds, early stopping after 50 rounds, then
           xgb.train for len(cv_result) rounds on all training rows; the prediction is
           exp of the booster's output.

Seeds: the author sets none; xgboost's default seed 0 of the booster and of xgb.cv's
folds is replaced by the run seed (with seed 0 the run is the author's). n_trees and
silent are kept in the parameters as written; xgboost 3 ignores both with a warning.
xgboost 3 has no `feval`: the author's metric goes in as `custom_metric`, which for
reg:linear hands it the same margins (20.10/7, the same patch as in the E71 original).
The early stopping is decided on the last metric of the list. Since xgboost 1.0.0 the
metrics keep their order, so that is the author's R², which xgboost minimizes (r2 is not
among the metrics it maximizes): cv stops after one round and the model is near-constant.
xgboost 0.60–0.90 sorted the cv metrics by name and stopped on test-rmse (sources of
those tags; not run). The adapter keeps today's behaviour, as the E71 original does
(20.10/7); see the REVIEW in check.json.

Not carried over: the duplicate/constant prints, plots and EDA (cells 4–5, 13, 15),
show_dataframe (cell 8), the train predictions (cell 12, plots only) and the submission,
whose write is commented out by the author (cell 16); the test prediction y_pred is
computed in cell 12 and is what is carried over.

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
from sklearn.pipeline import Pipeline

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "yohanb/categorical-features-encoding-xgb-0-554"
COMPETITION = "mercedes-benz-greener-manufacturing"
TASK = "regression"
TARGET = "y"
METRIC = "r2"
MSS_COLUMNS = ("X0", "X127", "X314")  # 20.10/4
# The booster settings live in a parameter dict inside the wrapper; mpfi moves them by name.
MODEL_PARAMS = ("max_depth", "subsample")
SPLIT_SEED = kaggle.SPLIT_SEED
ID = "ID"

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))


def _is_text(column: pd.Series) -> bool:
    return column.dtype == 'object' or pd.api.types.is_string_dtype(column)


class AuthorEncoding(BaseEstimator, TransformerMixin):
    """Cells 3, 6, 8 and 10: rank encoding by the training target, duplicate and constant columns dropped."""

    def fit(self, X: pd.DataFrame, y: Any) -> "AuthorEncoding":
        train = X.copy()
        train.insert(1, TARGET, np.asarray(y))
        self.cat_cols_ = [c for c in train.columns if _is_text(train[c])]
        d: dict[str, list[str]] = {}
        done: list[int] = []
        cols = train.columns.values
        for c in cols:
            d[c] = []
        for i in range(len(cols)):
            if i not in done:
                for j in range(i + 1, len(cols)):
                    if all(train[cols[i]] == train[cols[j]]):
                        done.append(j)
                        d[cols[i]].append(cols[j])
        self.dub_cols_ = [c for k in d for c in d[k]]
        self.const_cols_ = [c for c in cols if len(train[c].unique()) == 1]
        self.ranks_ = {}
        for c in self.cat_cols_:
            new_col = train.groupby(c)[TARGET].mean().sort_values().reset_index()
            self.ranks_[c] = new_col.reset_index().set_index(c).drop(TARGET, axis=1)['index'].to_dict()
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()
        for c in self.cat_cols_:
            ranks = self.ranks_[c]
            unseen = int(len(ranks.keys()) / 2)
            df[c + '_new'] = df[c].apply(lambda x, r=ranks, u=unseen: r[x] if x in r else u)
        dropped = set(self.const_cols_) | set(self.dub_cols_) | set(self.cat_cols_) | {TARGET, ID}
        return df.drop([c for c in df.columns if c in dropped], axis=1)


def _the_metric(y_pred: np.ndarray, y: xgb.DMatrix) -> tuple[str, float]:
    y_true = y.get_label()
    return 'r2', r2_score(y_true, y_pred)


class CvRoundsXGB(RegressorMixin, BaseEstimator):
    """Cell 12: rounds from xgb.cv with early stopping, then xgb.train on the log target."""

    def __init__(self, max_depth: int = 3, subsample: float = 0.95, random_state: int = 0) -> None:
        self.max_depth = max_depth
        self.subsample = subsample
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y: Any) -> "CvRoundsXGB":
        y_train = pd.Series(np.asarray(y, dtype=float))
        y_mean = y_train.mean()
        xgb_params = {
            'n_trees': 100,
            'eta': 0.005,
            'max_depth': self.max_depth,
            'subsample': self.subsample,
            'colsample_bytree': 0.6,
            'objective': 'reg:linear',
            'eval_metric': 'rmse',
            'base_score': np.log(y_mean),
            'silent': 1,
            'seed': self.random_state,
            'nthread': N_JOBS,
        }
        dtrain = xgb.DMatrix(X, np.log(y_train))
        cv_result = xgb.cv(xgb_params, dtrain, num_boost_round=2000, nfold=3,
                           early_stopping_rounds=50, custom_metric=_the_metric,
                           verbose_eval=False, show_stdv=False, seed=self.random_state)
        self.num_boost_rounds_ = len(cv_result)
        self.booster_ = xgb.train(dict(xgb_params, silent=0), dtrain,
                                  num_boost_round=self.num_boost_rounds_)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return np.asarray(np.exp(self.booster_.predict(xgb.DMatrix(X))))


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    return Pipeline([("encode", AuthorEncoding()), ("model", CvRoundsXGB())])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    train, held = frame.loc[~test], frame.loc[test]
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    pipeline.fit(train.drop(columns=[TARGET]), train[TARGET])
    predicted = pipeline.predict(held.drop(columns=[TARGET]))
    return RunResult(float(r2_score(held[TARGET], predicted)), held.index.to_numpy(), predicted)
