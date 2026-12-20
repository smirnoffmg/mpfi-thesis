"""CES adapter: Kaggle kernel alexpengxiao/preprocessing-model-averaging-by-xgb-lgb-1-39 (E70).

santander-value-prediction-challenge: the value of a customer's transaction, scored by
RMSLE. The notebook's model re-expressed as a scikit-learn Pipeline; the notebook is not
executed. Cell numbers are those of the .ipynb.

  features — the author's preparation (cells 2–8), fitted on every row at once like the
             author's train/test code: the training part first, the holdout after
             (`first_part` rows). The target is log1p (cell 2). On the training part:
             ID dropped, constant columns dropped, values rounded to 32 decimals,
             columns equal to an earlier column dropped (cell 2); the 1000 columns of
             highest importance in a RandomForestRegressor (default settings,
             random_state 7) fitted on 80 % of the training part (train_test_split
             random_state 5; cell 4). Then columns whose Kolmogorov–Smirnov test of the
             training part against the holdout gives p ≤ 0.01 and statistic > 0.3 are
             dropped (cell 6). Cell 8 adds, per part, the non-zero share-weighted sum,
             the count of non-zeros, the row sum (over the columns and the two just
             added, as written), and var, median, mean, std, max, min, skew, kurtosis of
             the non-zero values; the weights are the training part's non-zero shares.
             A SparseRandomProjection to 100 components is fitted on the selected
             columns of both parts together and appended.
  model    — the mean of XGBRegressor (colsample_bytree 0.055, colsample_bylevel 0.5,
             gamma 1.5, learning_rate 0.02, max_depth 32, reg:linear, min_child_weight
             57, 1000 trees, reg_alpha 0, reg_lambda 0, subsample 0.7, random_state 7)
             and LGBMRegressor (144 leaves, learning_rate 0.005, 720 trees, max_depth
             13, max_bin 55, bagging_fraction 0.8 every 5 iterations, feature_fraction
             0.9) fitted on the bare matrix (cells 10, 12); expm1 of the mean is the
             prediction. The author's AveragingModels (clone, fit each, mean of
             predictions) is sklearn's VotingRegressor without weights.

Seeds: model_seed s moves every seed of the notebook by s, so s = 0 is the author's
run: the split 5 + s, the forest 7 + s, xgboost 7 + s, LightGBM's default seeds
(data_random_seed 1, feature_fraction_seed 2, bagging_seed 3) + s. The author's
SparseRandomProjection has no seed; here it gets random_state s, and the E71 original
gets random_state 0 the same way (original-env/patches.md).

Behaviour on today's libraries (20.10/7), the same as the E71 check gives the original:
XGBRegressor's early_stopping_rounds=14 without an eval set was an unused booster
parameter in the xgboost of 2018 and is an error now, so it is left out (no early
stopping, 1000 trees, as the author's model ran); silent and nthread are left out too
(unused, or the same as n_jobs). The forest's default is 100 trees today (10 in 2018).

Not carried over: the printed forest RMSE (cell 4) and the three 5-fold CV scores of
cell 10 (they change no model), the submission file (cell 12). Columns equal to an
earlier column are found by `DataFrame.duplicated` over the transposed values: the same
set as the author's pairwise np.array_equal loop on data without NaN, in a second
instead of minutes.

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
RMSLE of the target, predictions in the target's scale.
"""

import os
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.stats import ks_2samp
from sklearn import random_projection
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import RandomForestRegressor, VotingRegressor
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "alexpengxiao/preprocessing-model-averaging-by-xgb-lgb-1-39"
COMPETITION = "santander-value-prediction-challenge"
TASK = "regression"
TARGET = "target"
METRIC = "rmsle"
MSS_COLUMNS = ("f190486d6", "024c577b9", "5c6487af1")  # 20.10/4
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))
NUM_OF_DECIMALS = 32
NUM_OF_FEATURES = 1000
THRESHOLD_P_VALUE = 0.01
THRESHOLD_STATISTIC = 0.3
NUM_OF_COM = 100


def rmsle(y: Any, predicted: Any) -> float:
    diff = np.log1p(np.asarray(y, dtype=float)) - np.log1p(np.asarray(predicted, dtype=float))
    return float(np.sqrt(np.mean(np.power(diff, 2))))


def _row_stats(part: pd.DataFrame, weight: np.ndarray) -> pd.DataFrame:
    part = part.copy()
    nonzero = part[part != 0]
    part["weight_count"] = (nonzero * weight).sum(axis=1)
    part["count_not0"] = (part != 0).sum(axis=1)
    part["sum"] = part.sum(axis=1)
    part["var"] = nonzero.var(axis=1)
    part["median"] = nonzero.median(axis=1)
    part["mean"] = nonzero.mean(axis=1)
    part["std"] = nonzero.std(axis=1)
    part["max"] = nonzero.max(axis=1)
    part["min"] = nonzero.min(axis=1)
    part["skew"] = nonzero.skew(axis=1)
    part["kurtosis"] = nonzero.kurtosis(axis=1)
    return part


class AuthorFeatures(BaseEstimator, TransformerMixin):
    """Cells 2–8 over every row; y is the log1p target of the first `first_part` rows."""

    def __init__(self, first_part: int = 0, random_state: int = 0) -> None:
        self.first_part = first_part
        self.random_state = random_state

    def _parts(self, X: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
        X = X.drop(columns=["ID"], errors="ignore").reset_index(drop=True)
        cut = self.first_part or len(X)
        return X.iloc[:cut], X.iloc[cut:].reset_index(drop=True)

    def fit(self, X: pd.DataFrame, y: Any) -> "AuthorFeatures":
        train, test = self._parts(X)
        y = np.asarray(y)[: len(train)]
        train = train.drop(columns=train.columns[train.nunique() == 1])
        train = train.round(NUM_OF_DECIMALS)
        duplicated = pd.DataFrame(train.to_numpy(dtype=float).T).duplicated(keep="first").to_numpy()
        train = train.loc[:, ~duplicated]
        x1, _, y1, _ = train_test_split(train, y, test_size=0.20, random_state=5 + self.random_state)
        forest = RandomForestRegressor(n_jobs=N_JOBS, random_state=7 + self.random_state).fit(x1, y1)
        col = pd.DataFrame({"importance": forest.feature_importances_, "feature": train.columns}).sort_values(
            by=["importance"], ascending=[False])[:NUM_OF_FEATURES]["feature"].values
        train = train[col]
        test = test[col].round(NUM_OF_DECIMALS)
        diff_cols = []
        for c in train.columns:
            statistic, pvalue = ks_2samp(train[c].values, test[c].values)
            if pvalue <= THRESHOLD_P_VALUE and np.abs(statistic) > THRESHOLD_STATISTIC:
                diff_cols.append(c)
        self.columns_ = [c for c in train.columns if c not in diff_cols]
        self.weight_ = ((train[self.columns_] != 0).sum() / len(train)).values
        self.projection_ = random_projection.SparseRandomProjection(
            n_components=NUM_OF_COM, random_state=self.random_state
        ).fit(pd.concat([train[self.columns_], test[self.columns_]]))
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        train, test = self._parts(X)
        train = train[self.columns_].round(NUM_OF_DECIMALS)
        test = test[self.columns_].round(NUM_OF_DECIMALS)
        projected = pd.DataFrame(
            self.projection_.transform(pd.concat([train, test])),
            columns=[f"RandomProjection{i}" for i in range(NUM_OF_COM)],
        )
        stats = pd.concat([_row_stats(train, self.weight_), _row_stats(test, self.weight_)])
        projected.index = stats.index
        return pd.concat([stats, projected], axis=1)


def _xgb() -> xgb.XGBRegressor:
    return xgb.XGBRegressor(colsample_bytree=0.055, colsample_bylevel=0.5, gamma=1.5, learning_rate=0.02,
                            max_depth=32, objective="reg:linear", booster="gbtree", min_child_weight=57,
                            n_estimators=1000, reg_alpha=0, reg_lambda=0, eval_metric="rmse",
                            subsample=0.7, n_jobs=N_JOBS, random_state=7)


def _lgb() -> lgb.LGBMRegressor:
    return lgb.LGBMRegressor(objective="regression", num_leaves=144, learning_rate=0.005, n_estimators=720,
                             max_depth=13, metric="rmse", is_training_metric=True, max_bin=55,
                             bagging_fraction=0.8, verbose=-1, bagging_freq=5, feature_fraction=0.9,
                             data_random_seed=1, feature_fraction_seed=2, bagging_seed=3, n_jobs=N_JOBS)


class Matrix(BaseEstimator, TransformerMixin):
    """Cell 12 fits on train.values: the models see a bare matrix, columns in order."""

    def fit(self, X: Any, y: Any = None) -> "Matrix":
        return self

    def transform(self, X: Any) -> np.ndarray:
        return np.asarray(X, dtype=float)


def build_pipeline() -> Pipeline:
    return Pipeline([
        ("features", AuthorFeatures()),
        ("matrix", Matrix()),
        ("model", VotingRegressor([("xgb", _xgb()), ("lgb", _lgb())])),
    ])


def _seed(pipeline: Pipeline, s: int) -> Pipeline:
    params = pipeline.get_params()
    moves = {"features__random_state": s, "model__xgb__random_state": 7 + s,
             "model__lgb__data_random_seed": 1 + s, "model__lgb__feature_fraction_seed": 2 + s,
             "model__lgb__bagging_seed": 3 + s}
    return pipeline.set_params(**{k: v for k, v in moves.items() if k in params})


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    train, held = frame.loc[~test], frame.loc[test]
    pipeline = _seed(pipeline, model_seed)
    if "features" in pipeline.named_steps:
        pipeline.set_params(features__first_part=len(train))
    prepare, model = pipeline[:-1], pipeline.steps[-1][1]
    y = np.log1p(train[TARGET].to_numpy(dtype=float))
    features = prepare.fit_transform(pd.concat([train, held]).drop(columns=[TARGET]), y)
    model.fit(features[: len(train)], y)
    predicted = np.expm1(model.predict(features[len(train):]))
    return RunResult(rmsle(held[TARGET], predicted), held.index.to_numpy(), predicted)
