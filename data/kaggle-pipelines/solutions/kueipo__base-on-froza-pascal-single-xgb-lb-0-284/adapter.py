"""CES adapter: Kaggle kernel kueipo/base-on-froza-pascal-single-xgb-lb-0-284 (E70).

porto-seguro-safe-driver-prediction: whether a driver files a claim within a year. The
script's single XGBoost re-expressed as a scikit-learn Pipeline; the script is not
executed. Line numbers are those of base-on-froza-pascal-single-xgb-lb-0-284.py.

  features — the author's feature code, kept as written: id dropped (l. 29–30), the
             ps_calc_* columns dropped (l. 33–35), Pascal's reconstruction of ps_reg_03
             into ps_reg_A and ps_reg_M with 19 and 51 (the values of a missing -1) set
             to -1 (l. 43–57), then the Forza baseline (l. 65–96): ps_car_13 ×
             ps_reg_03, the count of -1 values, above-median and above-mean flags of
             every non-binary column and one-hot columns of every column with 3–6
             values. Medians, means and the values for one-hot are those of the
             training part (l. 65–68), fitted in `fit`; the holdout is transformed with
             them, as the author's test is. The author maps transform_df over chunks of
             rows in a process pool (l. 86–93); it works row by row, so one call gives
             the same table.
  model    — xgb.train, binary:logistic, eta 0.025, max_depth 4, subsample 0.9,
             colsample_bytree 0.7, colsample_bylevel 0.7, min_child_weight 100,
             alpha 4, eval_metric auc plus the author's normalized Gini as feval, up to
             5000 rounds, stopping after 70 rounds without a better Gini (maximize) on a
             quarter of the rows it is trained on, split with the author's fixed
             random_state 99 (l. 100–138); the prediction uses the best iteration
             (l. 139, 143). The booster seed (99 at the author) is the run's model seed.

Behaviour on today's libraries (20.10/7), the same as the E71 check gives the original:
pandas 3 ignores replace(..., inplace=True) on a column taken from the frame (copy on
write), so the reconstruction's -1 replacement is assigned back, as the author's pandas
did in place; np.int is int; xgboost 2+ takes the best iteration as iteration_range
instead of ntree_limit=best_ntree_limit, the watchlist as evals= and the Gini as
custom_metric instead of feval (the Gini is rank based, so the probability xgboost hands
it gives the same value as the score); "silent" is passed and ignored, as xgboost 3
does with the author's dict.

Not carried over: the training log (verbose_eval), the doubled prediction of l. 139 and
143 (the same call twice), the unused skew (l. 67) and the submission file (l. 144).

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
the competition's normalized Gini, predictions are labels at the training part's class
share (20.10/5).

Data: the competition's training frame as check-data built it (E65), cached as
<data_dir>/frame.parquet on first load.
"""

import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "kueipo/base-on-froza-pascal-single-xgb-lb-0-284"
COMPETITION = "porto-seguro-safe-driver-prediction"
TASK = "binary"
TARGET = "target"
METRIC = "normalized_gini"
MSS_COLUMNS = ("ps_car_11_cat", "ps_calc_02", "ps_car_12")  # 20.10/4; ps_calc_02 is dropped by the author
# The booster's settings live in the wrapper's params dict; mpfi moves these by name (PPS).
MODEL_PARAMS = ("max_depth", "min_child_weight")
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))

PARAMS = {'eta': 0.025, 'max_depth': 4,
          'subsample': 0.9, 'colsample_bytree': 0.7,
          'colsample_bylevel': 0.7,
          'min_child_weight': 100,
          'alpha': 4,
          'objective': 'binary:logistic', 'eval_metric': 'auc', 'seed': 99, 'silent': True}


def _recon(reg: float) -> tuple[int, int]:
    integer = int(np.round((40 * reg) ** 2))
    for a in range(32):
        if (integer - a) % 31 == 0:
            A = a
    M = (integer - A) // 31
    return A, M


def _prepare(X: pd.DataFrame) -> pd.DataFrame:
    df = X.drop(['id'], axis=1)
    unwanted = df.columns[df.columns.str.startswith('ps_calc_')]
    df = df.drop(unwanted, axis=1)
    df['ps_reg_A'] = df['ps_reg_03'].apply(lambda x: _recon(x)[0])
    df['ps_reg_M'] = df['ps_reg_03'].apply(lambda x: _recon(x)[1])
    df['ps_reg_A'] = df['ps_reg_A'].replace(19, -1)
    df['ps_reg_M'] = df['ps_reg_M'].replace(51, -1)
    return df


class AuthorFeatures(BaseEstimator, TransformerMixin):
    """Lines 29–96: the reconstruction and the Forza features, statistics of the training part."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorFeatures":
        train = _prepare(X)
        self.d_median_ = train.median(axis=0)
        self.d_mean_ = train.mean(axis=0)
        self.one_hot_ = {c: list(train[c].unique()) for c in train.columns if c not in ['id', 'target']}
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = _prepare(X).reset_index(drop=True)
        dcol = [c for c in df.columns if c not in ['id', 'target']]
        df['ps_car_13_x_ps_reg_03'] = df['ps_car_13'] * df['ps_reg_03']
        df['negative_one_vals'] = np.sum((df[dcol] == -1).values, axis=1)
        for c in dcol:
            if '_bin' not in c:
                df[c + str('_median_range')] = (df[c].values > self.d_median_[c]).astype(int)
                df[c + str('_mean_range')] = (df[c].values > self.d_mean_[c]).astype(int)
        for c in self.one_hot_:
            if len(self.one_hot_[c]) > 2 and len(self.one_hot_[c]) < 7:
                for val in self.one_hot_[c]:
                    df[c + '_oh_' + str(val)] = (df[c].values == val).astype(int)
        return df


def _ginic(actual: Any, pred: np.ndarray) -> float:
    actual = np.asarray(actual)
    n = len(actual)
    a_s = actual[np.argsort(pred)]
    a_c = a_s.cumsum()
    giniSum = a_c.sum() / a_s.sum() - (n + 1) / 2.0
    return giniSum / n


def _gini_normalized(a: Any, p: np.ndarray) -> float:
    if p.ndim == 2:
        p = p[:, 1]
    return _ginic(a, p) / _ginic(a, a)


def _gini_xgb(preds: np.ndarray, dtrain: xgb.DMatrix) -> tuple[str, float]:
    labels = dtrain.get_label()
    gini_score = _gini_normalized(labels, preds)
    return 'gini', gini_score


class EarlyStoppedXGB(ClassifierMixin, BaseEstimator):
    """Lines 124–143: xgb.train stopping on the Gini of a quarter split with random_state 99."""

    def __init__(self, params: dict[str, Any] | None = None, max_depth: int = 4,
                 min_child_weight: float = 100, split_seed: int = 99,
                 random_state: int = 0) -> None:
        self.params = params
        self.max_depth = max_depth
        self.min_child_weight = min_child_weight
        self.split_seed = split_seed
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y: Any) -> "EarlyStoppedXGB":
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        params = {**(self.params or {}), 'max_depth': self.max_depth,
                  'min_child_weight': self.min_child_weight, 'seed': self.random_state,
                  'nthread': N_JOBS}
        x1, x2, y1, y2 = train_test_split(X, y, test_size=0.25, random_state=self.split_seed)
        watchlist = [(xgb.DMatrix(x1, y1), 'train'), (xgb.DMatrix(x2, y2), 'valid')]
        self.booster_ = xgb.train(params, xgb.DMatrix(x1, y1), 5000, evals=watchlist,
                                  custom_metric=_gini_xgb, maximize=True, verbose_eval=False, early_stopping_rounds=70)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        positive = self.booster_.predict(
            xgb.DMatrix(X), iteration_range=(0, self.booster_.best_iteration + 1)
        )
        return np.column_stack([1 - positive, positive])

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.classes_[(self.predict_proba(X)[:, 1] >= 0.5).astype(int)]


def _normalized_gini(y: np.ndarray, p: np.ndarray) -> float:
    """The competition's Gini: ties in the score are broken by row order."""

    def gini(actual: np.ndarray, pred: np.ndarray) -> float:
        rows = np.asarray(np.c_[actual, pred, np.arange(len(actual))], dtype=float)
        rows = rows[np.lexsort((rows[:, 2], -rows[:, 1]))]
        return float((rows[:, 0].cumsum().sum() / rows[:, 0].sum() - (len(actual) + 1) / 2) / len(actual))

    return gini(y, p) / gini(y, y)


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    return Pipeline([("features", AuthorFeatures()), ("model", EarlyStoppedXGB(dict(PARAMS)))])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    features = frame.drop(columns=[TARGET])
    pipeline.fit(features.loc[~test], frame.loc[~test, TARGET])
    probabilities = pipeline.predict_proba(features.loc[test])[:, 1]
    metric = _normalized_gini(frame.loc[test, TARGET].to_numpy(), probabilities)
    labels = kaggle.labels_at_share(probabilities, float(frame.loc[~test, TARGET].mean()))
    return RunResult(float(metric), frame.index[test].to_numpy(), labels)
