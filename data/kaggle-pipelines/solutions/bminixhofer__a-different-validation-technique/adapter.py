"""CES adapter: Kaggle kernel bminixhofer/a-different-validation-technique (E70, 04.11.2026).

santander-value-prediction-challenge: the value of a customer's transaction. The
notebook's regressor re-expressed as a scikit-learn Pipeline; the notebook is not
executed. Cell numbers are those of a-different-validation-technique.ipynb.

  features — per-row statistics of the non-zero values of every raw column (cells 5–6:
             mean, std, max, min, sum, skewness, kurtosis, median, quartiles, geometric
             mean, the same of log1p, count and share of non-zeros; NaN for an all-zero
             row), computed row by row with the author's function. Then the raw columns
             kept by the author's mask (cell 19: a column is kept if it is the first of
             its duplicates OR has variance above zero, so the union keeps nearly every
             column — kept as written) go through TruncatedSVD (50 components) and
             FastICA (20) in a FeatureUnion fitted on the training part (cell 21). The
             model sees [statistics, SVD, ICA] (cell 22).
  model    — LightGBM regression on log(target) (cells 19, 24): lr 0.01, 16 leaves,
             min_child_samples 1, max_bin 300, colsample_bytree 0.5, min_child_weight 10,
             reg_lambda 0.1, up to 10000 rounds with early stopping after 100 on RMSE of
             the held-out fold; five folds by KFoldByTargetValue (cell 26: rows sorted by
             target, every fifth row to a fold — no randomness), the holdout prediction is
             the mean of exp(prediction) of the five fold models (cell 28).

Not carried over: the adversarial validation (cells 9–16: a LightGBM classifier of train
vs test rows on the row statistics; its out-of-fold scores only weight a printed RMSLE
and are saved as weights.npy, they never reach the regressor), the plot (cell 12), the
out-of-fold RMSLE prints (cell 28) and the submission file (cell 30).

Seeds: the author fixes random_state=100 on SVD and ICA and sets no LightGBM seed
(colsample_bytree 0.5 draws features); here the run's model seed goes to all three
(01.11 a). The fold split depends only on the target, so it has no seed.
Today's libraries (20.10/7): `row.nonzero()` (removed from pandas) is numpy's
`flatnonzero` of the row; LightGBM 4 takes early stopping as a callback; FastICA whitens
to unit variance (scikit-learn 1.3 default).

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
RMSLE (the competition's), predictions are target values.
"""

import os
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.stats import gmean, kurtosis, skew
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin
from sklearn.decomposition import FastICA, TruncatedSVD
from sklearn.metrics import mean_squared_log_error
from sklearn.model_selection import BaseCrossValidator
from sklearn.pipeline import FeatureUnion, Pipeline

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "bminixhofer/a-different-validation-technique"
COMPETITION = "santander-value-prediction-challenge"
TASK = "regression"
TARGET = "target"
METRIC = "rmsle"
MSS_COLUMNS = ("f190486d6", "024c577b9", "5c6487af1")  # 20.10/4
# The LightGBM settings live inside the wrapper; mpfi moves them by name (PPS).
MODEL_PARAMS = ("num_leaves", "min_child_samples")
SPLIT_SEED = kaggle.SPLIT_SEED
ID = "ID"

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))

LGB_PARAMS = {
    'objective': 'regression',
    'metric': 'rmse',
    'learning_rate': 0.01,
    'max_depth': -1,
    'max_bin': 300,
    'subsample': 1.0,
    'subsample_freq': 1,
    'colsample_bytree': 0.5,
    'min_child_weight': 10,
    'reg_lambda': 0.1,
    'reg_alpha': 0.0,
    'scale_pos_weight': 1,
    'zero_as_missing': False,
}
NAN_AGGS = ['non_zero_mean', 'non_zero_std', 'non_zero_max', 'non_zero_min', 'non_zero_sum',
            'non_zero_skewness', 'non_zero_kurtosis', 'non_zero_median', 'non_zero_q1',
            'non_zero_q3', 'non_zero_gmean', 'non_zero_log_mean', 'non_zero_log_std',
            'non_zero_log_max', 'non_zero_log_min', 'non_zero_log_sum', 'non_zero_log_skewness',
            'non_zero_log_kurtosis', 'non_zero_log_median', 'non_zero_log_q1', 'non_zero_log_q3',
            'non_zero_log_gmean', 'non_zero_count', 'non_zero_fraction']


def aggregate_row(row: pd.Series) -> pd.Series:
    """Cell 5, as written but for the removed Series.nonzero."""
    non_zero_values = row.iloc[np.flatnonzero(row.to_numpy())].astype(float)
    if non_zero_values.empty:
        aggs = {name: np.nan for name in NAN_AGGS}
    else:
        aggs = {
            'non_zero_mean': non_zero_values.mean(),
            'non_zero_std': non_zero_values.std(),
            'non_zero_max': non_zero_values.max(),
            'non_zero_min': non_zero_values.min(),
            'non_zero_sum': non_zero_values.sum(),
            'non_zero_skewness': skew(non_zero_values),
            'non_zero_kurtosis': kurtosis(non_zero_values),
            'non_zero_median': non_zero_values.median(),
            'non_zero_q1': np.percentile(non_zero_values, q=25),
            'non_zero_q3': np.percentile(non_zero_values, q=75),
            'non_zero_gmean': gmean(non_zero_values),
            'non_zero_log_mean': np.log1p(non_zero_values).mean(),
            'non_zero_log_std': np.log1p(non_zero_values).std(),
            'non_zero_log_max': np.log1p(non_zero_values).max(),
            'non_zero_log_min': np.log1p(non_zero_values).min(),
            'non_zero_log_sum': np.log1p(non_zero_values).sum(),
            'non_zero_log_skewness': skew(np.log1p(non_zero_values)),
            'non_zero_log_kurtosis': kurtosis(np.log1p(non_zero_values)),
            'non_zero_log_median': np.log1p(non_zero_values).median(),
            'non_zero_log_q1': np.percentile(np.log1p(non_zero_values), q=25),
            'non_zero_log_q3': np.percentile(np.log1p(non_zero_values), q=75),
            'non_zero_log_gmean': gmean(np.log1p(non_zero_values)),
            'non_zero_count': non_zero_values.count(),
            'non_zero_fraction': non_zero_values.count() / row.count()
        }
    return pd.Series(aggs, index=list(aggs.keys()))


class AuthorFeatures(BaseEstimator, TransformerMixin):
    """Cells 5–6 and 19–22: row statistics next to SVD and ICA of the masked columns."""

    def __init__(self, random_state: int = 100) -> None:
        self.random_state = random_state

    @staticmethod
    def _raw(X: pd.DataFrame) -> pd.DataFrame:
        return X.drop(columns=[ID], errors="ignore")

    def _decomposer(self) -> FeatureUnion:
        return FeatureUnion([
            ('svd', TruncatedSVD(n_components=50, random_state=self.random_state)),
            ('ica', FastICA(n_components=20, random_state=self.random_state))
        ])

    def _fit_mask(self, x_train: np.ndarray) -> np.ndarray:
        _, unique_indices = np.unique(x_train, return_index=True, axis=1)
        variance_greater_zero = x_train.var(axis=0) > 0
        mask = np.zeros(x_train.shape[1], dtype=bool)
        mask[unique_indices] = True
        mask[variance_greater_zero] = True
        self.mask_ = mask
        return x_train[:, mask]

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorFeatures":
        self.decomposer_ = self._decomposer().fit(self._fit_mask(self._raw(X).values))
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        raw = self._raw(X)
        eng_features = raw.apply(aggregate_row, axis=1)
        decomposed = self.decomposer_.transform(raw.values[:, self.mask_])
        return np.hstack([eng_features.values, decomposed])

    def fit_transform(self, X: pd.DataFrame, y: Any = None, **fit_params: Any) -> np.ndarray:
        # The author's fit_transform of the FeatureUnion (cell 21): SVD and ICA return their
        # training components, which differ in the last bits from transform of the same rows.
        raw = self._raw(X)
        self.decomposer_ = self._decomposer()
        decomposed = self.decomposer_.fit_transform(self._fit_mask(raw.values))
        eng_features = raw.apply(aggregate_row, axis=1)
        return np.hstack([eng_features.values, decomposed])


class KFoldByTargetValue(BaseCrossValidator):
    """Cell 26 as written (shuffle and random_state are ignored by the author's code)."""

    def __init__(self, n_splits: int = 3, shuffle: bool = False, random_state: Any = None) -> None:
        self.n_splits = n_splits
        self.shuffle = shuffle
        self.random_state = random_state

    def _iter_test_indices(self, X: Any, y: Any = None, groups: Any = None) -> Any:
        n_samples = X.shape[0]
        indices = np.arange(n_samples)
        sorted_idx_vals = sorted(zip(indices, X), key=lambda x: x[1])
        indices = [idx for idx, val in sorted_idx_vals]
        for split_start in range(self.n_splits):
            yield indices[split_start::self.n_splits]

    def get_n_splits(self, X: Any = None, y: Any = None, groups: Any = None) -> int:
        return self.n_splits


class FoldAveragedLightGBM(RegressorMixin, BaseEstimator):
    """Cell 28: five LightGBM models on log(target), each stopping on its own fold."""

    def __init__(self, params: dict[str, Any] | None = None, n_splits: int = 5,
                 stopping_rounds: int = 100, random_state: int = 0, num_leaves: int = 16,
                 min_child_samples: int = 1) -> None:
        self.params = params
        self.n_splits = n_splits
        self.stopping_rounds = stopping_rounds
        self.random_state = random_state
        self.num_leaves = num_leaves
        self.min_child_samples = min_child_samples

    def fit(self, X: np.ndarray, y: Any) -> "FoldAveragedLightGBM":
        y_train = pd.Series(np.log(np.asarray(y, dtype=float)))
        params = {**(self.params or {}), "seed": self.random_state, "num_threads": N_JOBS,
                  "verbose": -1, "num_leaves": self.num_leaves,
                  "min_child_samples": self.min_child_samples}
        cv = KFoldByTargetValue(n_splits=self.n_splits)
        self.models_ = []
        for train_index, valid_index in cv.split(y_train):
            dtrain = lgb.Dataset(X[train_index], label=y_train[train_index])
            dvalid = lgb.Dataset(X[valid_index], label=y_train[valid_index])
            self.models_.append(lgb.train(
                params, dtrain, num_boost_round=10000, valid_sets=[dtrain, dvalid],
                valid_names=['train', 'valid'],
                callbacks=[lgb.early_stopping(self.stopping_rounds, verbose=False)],
            ))
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        test_preds = np.zeros(len(X))
        for model in self.models_:
            test_preds += np.exp(model.predict(X)) / self.n_splits
        return test_preds


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    return Pipeline([("features", AuthorFeatures()),
                     ("model", FoldAveragedLightGBM(dict(LGB_PARAMS)))])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    features = frame.drop(columns=[TARGET])
    pipeline.fit(features.loc[~test], frame.loc[~test, TARGET].to_numpy())
    predicted = pipeline.predict(features.loc[test])
    metric = float(np.sqrt(mean_squared_log_error(frame.loc[test, TARGET], predicted)))
    return RunResult(metric, frame.index[test].to_numpy(), predicted)
