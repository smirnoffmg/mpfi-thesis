"""CES adapter: Kaggle kernel paulrohan2020/tutorial-lightgbm-xgboost-catboost-top-11 (E70, 01.11.2026).

santander-value-prediction-challenge: the value of a customer's transactions. The
notebook's pipeline re-expressed as a scikit-learn Pipeline; the notebook is not
executed. Cell numbers are those of tutorial-lightgbm-xgboost-catboost-top-11.ipynb.

  select   — ID and target dropped (cell 31); columns whose standard deviation on the
             training rows is 0 dropped (cell 13); duplicated column names dropped
             (cell 15: the competition's names are unique, so nothing goes); columns with
             fewer than two distinct values on the training rows dropped (cell 29, nothing
             left to drop after cell 13).
  model    — log1p of the target (cell 31); a 20 % split of the rows it is trained on
             (random_state 42, cell 31) for early stopping of all three models;
             LightGBM regression, 100 leaves, lr 0.001, bagging_fraction 0.6,
             feature_fraction 0.6, seed and bagging_seed 42, up to 5000 rounds, stopping
             after 100, the training set also in valid_sets (cells 33–34); XGBoost
             reg:squarederror, eta 0.001, max_depth 10, subsample 0.6,
             colsample_bytree 0.6, alpha 0.001, random_state 42, 50 rounds, stopping after
             100 on the split, trees up to the best iteration (cells 38, 40); CatBoost 500
             iterations, lr 0.01, depth 10, RMSE, random_seed 42, bagging_temperature 0.2,
             overfitting detector Iter with od_wait 20, use_best_model on the split
             (cell 43); each back through expm1 and blended 0.5 · LightGBM + 0.3 · XGBoost
             + 0.2 · CatBoost (cell 47, written by cell 49 — the only submission file).

"bagging_frequency" is not a LightGBM parameter (bagging_freq is); LightGBM ignores it
with a warning, so no bags are drawn and bagging_fraction does nothing — kept as written.
XGBoost's 50 rounds at eta 0.001 barely move off the base score; kept as written.

Seeds: the run's model seed s moves every model seed of the author by s: LightGBM seed
and bagging_seed 42 + s, XGBoost random_state 42 + s, CatBoost random_seed 42 + s, so
s = 0 is the author's run. The early-stopping split keeps the author's 42.

Behaviour on today's libraries (20.10/7), the same as the E71 check gives the original:
early_stopping_rounds, verbose_eval and evals_result of lgb.train are LightGBM 4
callbacks (which skip the training set when they decide to stop); the trees up to the
best iteration (the author's ntree_limit=best_ntree_limit) are taken by iteration_range;
tree_method gpu_hist is the hist algorithm on the CPU, as the Mac has no CUDA (xgboost 3
reads gpu_hist as hist on device cuda).

Not carried over: nvidia-smi, head/info/shape/NaN printouts and the target plot
(cells 2–11, 17), the memory-usage and get_dummies/sparse experiments whose results are
not used (cells 19–26), the feature-importance printout (cell 36), the unused `sub` of
cell 45, the submission file, and the unused imports (TfidfVectorizer, CountVectorizer,
TruncatedSVD, preprocessing, seaborn, matplotlib, IPython.display).

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
RMSLE (the competition's), predictions are target values.

Data: the competition's training frame as check-data built it (E65), cached as
<data_dir>/frame.parquet on first load (4459 × 4993, sha256
1dbdb7f6b4ed51a2af5eccb3d9d52cb5e2d8a710275d7c0d06bf4c435fde4306).
"""

import os
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from catboost import CatBoostRegressor
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "paulrohan2020/tutorial-lightgbm-xgboost-catboost-top-11"
COMPETITION = "santander-value-prediction-challenge"
TASK = "regression"
TARGET = "target"
METRIC = "rmsle"
MSS_COLUMNS = ("f190486d6", "024c577b9", "5c6487af1")  # 20.10/4
# The boosters are built in fit; mpfi moves their settings by these names (PPS).
MODEL_PARAMS = ("num_leaves", "max_depth", "depth")
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))
AUTHOR_SEED = 42
LGB_PARAMS = {
    "objective": "regression", "metric": "rmse", "learning_rate": 0.001,
    "bagging_fraction": 0.6, "feature_fraction": 0.6, "bagging_frequency": 6,
}
XGB_PARAMS = {"objective": "reg:squarederror", "eval_metric": "rmse", "eta": 0.001,
              "subsample": 0.6, "colsample_bytree": 0.6, "alpha": 0.001,
              "tree_method": "hist"}
CAT_PARAMS = {"iterations": 500, "learning_rate": 0.01, "eval_metric": "RMSE",
              "bagging_temperature": 0.2, "od_type": "Iter", "od_wait": 20}


class AuthorSelection(BaseEstimator, TransformerMixin):
    """Cells 13, 15, 29, 31: columns kept by the training rows."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorSelection":
        X = X.drop(columns=["ID"], errors="ignore")
        X = X.drop(columns=[c for c in X.columns if X[c].std() == 0])
        X = X.loc[:, ~X.columns.duplicated()]
        self.columns_ = [c for c in X.columns if len(np.unique(X[c])) >= 2]
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return X[self.columns_]


class LgbXgbCatBlend(RegressorMixin, BaseEstimator):
    """Cells 31–47: three boosters on log1p, stopped early on one split, blended after expm1."""

    def __init__(self, num_leaves: int = 100, max_depth: int = 10, depth: int = 10,
                 valid_seed: int = AUTHOR_SEED, random_state: int = 0) -> None:
        self.num_leaves = num_leaves
        self.max_depth = max_depth
        self.depth = depth
        self.valid_seed = valid_seed
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y: Any) -> "LgbXgbCatBlend":
        seed = AUTHOR_SEED + self.random_state
        target = np.log1p(np.asarray(y, dtype=float))
        dev_X, val_X, dev_y, val_y = train_test_split(
            X, target, test_size=0.2, random_state=self.valid_seed
        )
        lgb_params = {**LGB_PARAMS, "num_leaves": self.num_leaves, "bagging_seed": seed,
                      "verbosity": -1, "seed": seed, "num_threads": N_JOBS}
        lg_train = lgb.Dataset(dev_X, label=dev_y)
        lg_validation = lgb.Dataset(val_X, label=val_y)
        self.lgb_ = lgb.train(
            lgb_params, lg_train, 5000, valid_sets=[lg_train, lg_validation],
            callbacks=[lgb.early_stopping(100, verbose=False)],
        )
        xgb_params = {**XGB_PARAMS, "max_depth": self.max_depth, "random_state": seed,
                      "nthread": N_JOBS, "verbosity": 0}
        training_data, validation_data = xgb.DMatrix(dev_X, dev_y), xgb.DMatrix(val_X, val_y)
        self.xgb_ = xgb.train(
            xgb_params, training_data, 50,
            evals=[(training_data, "train"), (validation_data, "valid")],
            maximize=False, early_stopping_rounds=100, verbose_eval=False,
        )
        self.cat_ = CatBoostRegressor(**CAT_PARAMS, depth=self.depth, random_seed=seed,
                                      thread_count=N_JOBS, verbose=False,
                                      allow_writing_files=False)
        self.cat_.fit(dev_X, dev_y, eval_set=(val_X, val_y), use_best_model=True)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        pred_lgb = np.expm1(self.lgb_.predict(X, num_iteration=self.lgb_.best_iteration))
        pred_xgb = np.expm1(self.xgb_.predict(
            xgb.DMatrix(X), iteration_range=(0, self.xgb_.best_iteration + 1)
        ))
        pred_cat = np.expm1(self.cat_.predict(X))
        return pred_lgb * 0.5 + pred_xgb * 0.3 + pred_cat * 0.2


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    return Pipeline([("select", AuthorSelection()), ("model", LgbXgbCatBlend())])


def rmsle(y: Any, y0: Any) -> float:
    return float(np.sqrt(np.mean(np.power(np.log1p(y) - np.log1p(y0), 2))))


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    features = frame.drop(columns=[TARGET])
    pipeline.fit(features.loc[~test], frame.loc[~test, TARGET])
    predicted = pipeline.predict(features.loc[test])
    return RunResult(rmsle(frame.loc[test, TARGET], predicted), frame.index[test].to_numpy(), predicted)
