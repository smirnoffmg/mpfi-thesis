"""CES adapter: Kaggle kernel sudosudoohio/stratified-kfold-xgboost-eda-tutorial-0-281 (E70, 01.11.2026).

porto-seguro-safe-driver-prediction: whether a driver files a claim within a year. The
notebook's mean of five XGBoost folds re-expressed as a scikit-learn Pipeline; the
notebook is not executed. Cell numbers are those of the .ipynb.

  read   — cell 4: "-1" is a gap in every column (`na_values=-1`); cells 20–21: the
           ps_calc_ columns are dropped (their names taken from the training part, as
           the author takes them from train and drops them from test too); cell 30: the
           features are every other column but id, as one float matrix (`.values`).
  model  — cells 23, 26, 33: five unshuffled StratifiedKFold folds of the rows it is
           trained on; on each fold an XGBoost booster (binary:logistic, eta 0.025,
           max_depth 7, min_child_weight 10, max_delta_step 1.8, colsample_bytree 0.4,
           subsample 0.8, gamma 0.65; `num_boost_round` 700 is in the params dict, where
           xgb.train ignores it) trained for up to 1600 rounds, stopping after 70 rounds
           without a better normalized Gini (cell 18, `gini_xgb`, maximize) on the last
           entry of the watchlist, the fold held out; it predicts with best_ntree_limit
           trees. The score is the sum of the five predictions, each divided by 5, in fold
           order, starting from zero (cell 32).

Seeds: the author sets none. XGBoost's default seed is 0, so `seed` = random_state, and
at random_state 0 the booster runs with the author's implicit seed. StratifiedKFold has
random_state 42 but no shuffle, so the folds are fixed (scikit-learn of 2017 ignored
the seed there).

Behaviour on today's libraries (20.10/7), the same as the E71 check gives the original:
`np.float` → float; xgboost takes the watchlist as `evals=` and the Gini as
`custom_metric`; `ntree_limit=best_ntree_limit` is `iteration_range=(0,
best_iteration + 1)`; StratifiedKFold no longer accepts random_state without shuffle,
where it had no effect.

Not carried over: the missing-value check (cell 6), the plots (cells 11, 14), the
unused `features`/`targets` arrays (cell 9), printing and the submission file (cell 35).

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
ROC AUC (the competition's normalized Gini is 2·AUC − 1), predictions are labels at the
training part's class share (20.10/5).

Data: the competition's training frame as check-data built it (E65), "-1" kept as in
the file (the read step turns it into gaps), cached as <data_dir>/frame.parquet on first
load.
"""

import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "sudosudoohio/stratified-kfold-xgboost-eda-tutorial-0-281"
COMPETITION = "porto-seguro-safe-driver-prediction"
TASK = "binary"
TARGET = "target"
METRIC = "roc_auc"
MSS_COLUMNS = ("ps_car_11_cat", "ps_calc_02", "ps_car_12")  # 20.10/4
# The booster's settings live inside the fold wrapper; mpfi moves them by name (PPS).
MODEL_PARAMS = ("max_depth", "min_child_weight")
SPLIT_SEED = kaggle.SPLIT_SEED
KEY = "id"

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))

PARAMS = {'objective': 'binary:logistic', 'max_delta_step': 1.8, 'colsample_bytree': 0.4,
          'subsample': 0.8, 'eta': 0.025, 'gamma': 0.65, 'num_boost_round': 700}


def gini(actual: Any, pred: Any) -> float:
    rows = np.asarray(np.c_[actual, pred, np.arange(len(actual))], dtype=float)
    rows = rows[np.lexsort((rows[:, 2], -1 * rows[:, 1]))]
    gini_sum = rows[:, 0].cumsum().sum() / rows[:, 0].sum()
    gini_sum -= (len(actual) + 1) / 2.
    return float(gini_sum / len(actual))


def gini_xgb(preds: np.ndarray, dtrain: xgb.DMatrix) -> tuple[str, float]:
    labels = dtrain.get_label()
    return 'gini', gini(labels, preds) / gini(labels, labels)


class AuthorRead(BaseEstimator, TransformerMixin):
    """Cells 4, 20–21, 30: gaps, no ps_calc_ columns, no id."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorRead":
        self.drop_ = [c for c in X.columns if c.startswith('ps_calc_')]
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.replace(-1, np.nan).drop(columns=self.drop_)
        return X.drop(columns=[KEY], errors="ignore")


class XgbFolds(ClassifierMixin, BaseEstimator):
    """Cell 33: one XGBoost booster per StratifiedKFold fold, each stopping on its held-out fold."""

    def __init__(self, kfold: int = 5, max_depth: int = 7, min_child_weight: float = 10.0,
                 random_state: int = 0) -> None:
        self.kfold = kfold
        self.max_depth = max_depth
        self.min_child_weight = min_child_weight
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y: Any) -> "XgbFolds":
        X = X.values
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        params = {'min_child_weight': self.min_child_weight, **PARAMS, 'max_depth': self.max_depth,
                  'seed': self.random_state, 'nthread': N_JOBS}
        self.models_ = []
        for train_index, test_index in StratifiedKFold(n_splits=self.kfold).split(X, y):
            d_train = xgb.DMatrix(X[train_index], y[train_index])
            d_valid = xgb.DMatrix(X[test_index], y[test_index])
            model = xgb.train(params, d_train, 1600, evals=[(d_train, 'train'), (d_valid, 'valid')],
                              early_stopping_rounds=70, custom_metric=gini_xgb, maximize=True,
                              verbose_eval=False)
            self.models_.append(model)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        d_test = xgb.DMatrix(X.values)
        score = np.zeros(len(X))
        for model in self.models_:
            score += model.predict(d_test, iteration_range=(0, model.best_iteration + 1)) / self.kfold
        return np.column_stack([1 - score, score])

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.classes_[(self.predict_proba(X)[:, 1] >= 0.5).astype(int)]


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    return Pipeline([("read", AuthorRead()), ("model", XgbFolds())])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    features = frame.drop(columns=[TARGET])
    pipeline.fit(features.loc[~test], frame.loc[~test, TARGET])
    probabilities = pipeline.predict_proba(features.loc[test])[:, 1]
    metric = roc_auc_score(frame.loc[test, TARGET], probabilities)
    labels = kaggle.labels_at_share(probabilities, float(frame.loc[~test, TARGET].mean()))
    return RunResult(float(metric), frame.index[test].to_numpy(), labels)
