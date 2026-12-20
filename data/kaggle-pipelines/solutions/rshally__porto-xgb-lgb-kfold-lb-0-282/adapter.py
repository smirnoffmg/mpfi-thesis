"""CES adapter: Kaggle kernel rshally/porto-xgb-lgb-kfold-lb-0-282 (E70, 01.11.2026).

porto-seguro-safe-driver-prediction: whether a driver files a claim within a year. The
notebook's blend of XGBoost and LightGBM folds re-expressed as a scikit-learn Pipeline;
the notebook is not executed. Cell numbers are those of the .ipynb.

  read   — the author's reading (cell 1): "-1" is a gap in every column
           (`na_values=-1`), the ps_calc_ columns are dropped, float64 columns become
           float32 and int64 columns int8 (all but id and the target, `columns[2:]`); the
           column types are taken from the training part and applied to the holdout, as
           the author takes them from train and applies them to test.
  model  — cell 3: the features are every column but id and target, as one float32
           matrix (`X.values`). Two unshuffled StratifiedKFold folds of the rows it is
           trained on; on each fold an XGBoost booster (binary:logistic, eta 0.02,
           max_depth 4, subsample 0.9, colsample_bytree 0.9, 200 rounds) stopping after
           100 rounds without a better normalized Gini on the other fold (cell 2,
           `gini_xgb`), predicting with best_ntree_limit + 50 trees; then on the same
           two folds a LightGBM booster (binary, lr 0.01, max_depth 10, max_bin 10,
           feature_fraction 0.8, bagging_fraction 0.9 every 10 rounds, min_data 500,
           200 rounds) stopping after 100 rounds on AUC and Gini (`gini_lgb`), predicting
           at its best iteration. The score is the sum of the four predictions, each
           divided by 4, in the author's order (xgb fold 1, 2, lgb fold 1, 2).

Kept as written: nrounds 200 and kfold 2, though the author's comments say "need to
change to 2000" and "to 5" — these are the values the notebook runs. The second
StratifiedKFold has random_state 1, but without shuffle the folds are the same as the
first's.

Seeds: the author sets none. XGBoost's default seed is 0, so `seed` = random_state;
LightGBM without `seed` uses data_random_seed 1, feature_fraction_seed 2 and
bagging_seed 3, so the adapter sets those to 1, 2, 3 + random_state. At random_state 0
both models run with the author's implicit seeds.

Behaviour on today's libraries (20.10/7), the same as the E71 check gives the original:
`np.float` → float; xgboost takes the watchlist as `evals=` and the Gini as
`custom_metric`, and `ntree_limit` is now `iteration_range`, capped at the trees built
(old xgboost used every tree when ntree_limit exceeded them; new xgboost refuses);
LightGBM takes early stopping as a callback; StratifiedKFold no longer accepts
random_state without shuffle, where it had no effect.

Not carried over: printing, `sub.head`, gc and the submission file.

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

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "rshally/porto-xgb-lgb-kfold-lb-0-282"
COMPETITION = "porto-seguro-safe-driver-prediction"
TASK = "binary"
TARGET = "target"
METRIC = "roc_auc"
MSS_COLUMNS = ("ps_car_11_cat", "ps_calc_02", "ps_car_12")  # 20.10/4
# The boosters' settings live inside the fold wrapper; mpfi moves them by name (PPS).
MODEL_PARAMS = ("xgb_max_depth", "lgb_max_depth")
SPLIT_SEED = kaggle.SPLIT_SEED
KEY = "id"

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))

XGB_PARAMS = {'eta': 0.02, 'subsample': 0.9, 'colsample_bytree': 0.9,
              'objective': 'binary:logistic', 'eval_metric': 'auc', 'silent': True}
LGB_PARAMS = {'metric': 'auc', 'learning_rate': 0.01, 'max_bin': 10, 'objective': 'binary',
              'feature_fraction': 0.8, 'bagging_fraction': 0.9, 'bagging_freq': 10, 'min_data': 500}
# LightGBM's defaults when `seed` is unset.
LGB_SEEDS = {'data_random_seed': 1, 'feature_fraction_seed': 2, 'bagging_seed': 3}


def gini(y: Any, pred: Any) -> float:
    g = np.asarray(np.c_[y, pred, np.arange(len(y))], dtype=float)
    g = g[np.lexsort((g[:, 2], -1 * g[:, 1]))]
    gs = g[:, 0].cumsum().sum() / g[:, 0].sum()
    gs -= (len(y) + 1) / 2.
    return float(gs / len(y))


def gini_xgb(pred: np.ndarray, y: xgb.DMatrix) -> tuple[str, float]:
    labels = y.get_label()
    return 'gini', gini(labels, pred) / gini(labels, labels)


def gini_lgb(preds: np.ndarray, dtrain: lgb.Dataset) -> tuple[str, float, bool]:
    labels = list(dtrain.get_label())
    return 'gini', gini(labels, preds) / gini(labels, labels), True


class AuthorRead(BaseEstimator, TransformerMixin):
    """Cell 1: gaps, dropped ps_calc_ columns and the narrow types, decided on the training part."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorRead":
        X = X.replace(-1, np.nan)
        self.drop_ = [c for c in X.columns if c.startswith('ps_calc_')]
        X = X.drop(columns=self.drop_)
        self.floats_ = list(X.select_dtypes(include=['float64']).columns)
        self.ints_ = [c for c in X.select_dtypes(include=['int64']).columns if c not in (KEY, TARGET)]
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.replace(-1, np.nan).drop(columns=self.drop_)
        for c in self.floats_:
            X[c] = X[c].astype(np.float32)
        for c in self.ints_:
            X[c] = X[c].astype(np.int8)
        return X.drop(columns=[KEY], errors="ignore")


class XgbLgbFolds(ClassifierMixin, BaseEstimator):
    """Cell 3: XGBoost on two folds, then LightGBM on the same two, each stopping on the other fold."""

    def __init__(self, nrounds: int = 200, kfold: int = 2, xgb_max_depth: int = 4,
                 lgb_max_depth: int = 10, random_state: int = 0) -> None:
        self.nrounds = nrounds
        self.kfold = kfold
        self.xgb_max_depth = xgb_max_depth
        self.lgb_max_depth = lgb_max_depth
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y: Any) -> "XgbLgbFolds":
        X = X.values
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        xgb_params = {**XGB_PARAMS, 'max_depth': self.xgb_max_depth, 'seed': self.random_state,
                      'nthread': N_JOBS}
        self.xgb_ = []
        for train_index, test_index in StratifiedKFold(n_splits=self.kfold).split(X, y):
            d_train = xgb.DMatrix(X[train_index], y[train_index])
            d_valid = xgb.DMatrix(X[test_index], y[test_index])
            model = xgb.train(xgb_params, d_train, self.nrounds,
                              evals=[(d_train, 'train'), (d_valid, 'valid')],
                              early_stopping_rounds=100, custom_metric=gini_xgb, maximize=True,
                              verbose_eval=False)
            self.xgb_.append((model, min(model.best_iteration + 1 + 50, model.num_boosted_rounds())))
        lgb_params = {**LGB_PARAMS, 'max_depth': self.lgb_max_depth, 'num_threads': N_JOBS,
                      'verbose': -1, **{k: v + self.random_state for k, v in LGB_SEEDS.items()}}
        self.lgb_ = []
        for train_index, test_index in StratifiedKFold(n_splits=self.kfold).split(X, y):
            model = lgb.train(lgb_params, lgb.Dataset(X[train_index], label=y[train_index]),
                              self.nrounds, lgb.Dataset(X[test_index], label=y[test_index]),
                              feval=gini_lgb, callbacks=[lgb.early_stopping(100, verbose=False)])
            self.lgb_.append(model)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        X = X.values
        score = np.zeros(len(X))
        for model, limit in self.xgb_:
            score += model.predict(xgb.DMatrix(X), iteration_range=(0, limit)) / (2 * self.kfold)
        for model in self.lgb_:
            score += model.predict(X, num_iteration=model.best_iteration) / (2 * self.kfold)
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
    return Pipeline([("read", AuthorRead()), ("model", XgbLgbFolds())])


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
