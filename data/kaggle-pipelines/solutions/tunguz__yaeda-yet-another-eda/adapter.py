"""CES adapter: Kaggle kernel tunguz/yaeda-yet-another-eda (E70, 03.11.2026).

santander-value-prediction-challenge: the value of a customer's transactions. The
notebook's pipeline re-expressed as a scikit-learn Pipeline; the notebook is not
executed. Cell numbers are those of yaeda-yet-another-eda.ipynb.

  select   — the test file's columns without ID (cell 30) less every column constant
             on the training rows (cells 27, 30: equal to its first row everywhere).
  model    — log(1 + target) (cell 61); KFold(5, shuffle, random_state 1054) over the
             training rows (cell 68). In each fold LightGBM gbdt regression, rmse,
             lr 0.01, 100 leaves, feature_fraction 0.4, bagging_fraction 0.6,
             min_child_weight 10, 400 rounds without validation (params of cell 64),
             at max_depth 5, 4, 6, 7, 8, 10, 12 (cells 68–74); each model's fold
             predictions on the holdout divided by 5 and summed, fold by fold. Then
             XGBoost reg:linear, rmse, eta 0.01, max_depth 10, subsample 0.6,
             colsample_bytree 0.6, alpha 0.001, random_state 42, up to 1000 rounds,
             stopping after 60 on the fold's validation rows (cell 79); the feature
             counts (get_fscore) of its last fold's booster, sorted ascending and
             reversed, give the first 2500 columns (cells 83–86), on which the same
             XGBoost runs again up to 1500 rounds (cell 88). Holdout predictions are
             those of the trees up to the best iteration (the author's ntree_limit).
             Blend of cell 89, the last submission (21.10/1):
             0.5·x9 + 0.5·(0.7·(0.75·(1.4·(1.6·l7 − 0.6·l6) − 0.4·l5)
             + 0.25·(−0.5·l1 − 0.5·l2 − l3 + 3·l4)) + 0.3·x8), back through exp(·) − 1.

bagging_fraction without bagging_freq draws no bags, as in the author's LightGBM; the
author's num_leaves 100 is capped by max_depth, as LightGBM does it.

Seeds: the author sets none in LightGBM, so its default seeds apply (data 1,
feature_fraction 2, bagging 3, drop 4, objective 5, extra 6). The run's model seed s
moves each of them by s, the KFold seed 1054 by s and XGBoost's random_state 42 by s,
so s = 0 is the author's run; the E71 noise run of the original makes the same changes
(patches-noise.json), the same as s = 1.

Behaviour on today's libraries (20.10/7), the same as the E71 check gives the original:
verbose_eval of lgb.train is gone in LightGBM 4 (without validation sets it printed
nothing); reg:linear is the old name of reg:squarederror and silent is ignored; the
watchlist is passed by name (evals), and ntree_limit=best_ntree_limit is
iteration_range=(0, best_iteration + 1); xgboost's default tree method is now hist.

Not carried over: EDA, descriptive statistics and plots (cells 3–59), the single
LightGBM on all rows and its submission (cells 63–66), the out-of-fold error printouts
and the earlier blends and submissions (cells 75–78, 81–82), the submission file.

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
RMSLE (the competition's), predictions are target values.

Data: the competition's training frame as check-data built it (E65), cached as
<data_dir>/frame.parquet on first load.
"""

import operator
import os
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "tunguz/yaeda-yet-another-eda"
COMPETITION = "santander-value-prediction-challenge"
TASK = "regression"
TARGET = "target"
METRIC = "rmsle"
MSS_COLUMNS = ("f190486d6", "024c577b9", "5c6487af1")  # 20.10/4
# The boosters are built in fit; mpfi moves their settings by these names (PPS).
MODEL_PARAMS = ("num_leaves", "xgb_max_depth")
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))
NR_SPLITS = 5
FOLD_SEED = 1054
XGB_SEED = 42
LGB_DEFAULT_SEEDS = {"data_random_seed": 1, "feature_fraction_seed": 2, "bagging_seed": 3,
                     "drop_seed": 4, "objective_seed": 5, "extra_seed": 6}
LGB_DEPTHS = (5, 4, 6, 7, 8, 10, 12)
LGB_PARAMS = {"boosting_type": "gbdt", "objective": "regression", "metric": "rmse",
              "learning_rate": 0.01, "feature_fraction": 0.4, "bagging_fraction": 0.6,
              "min_child_weight": 10}
XGB_PARAMS = {"objective": "reg:linear", "eval_metric": "rmse", "eta": 0.01,
              "subsample": 0.6, "colsample_bytree": 0.6, "alpha": 0.001, "silent": True}


class AuthorSelection(BaseEstimator, TransformerMixin):
    """Cells 27, 30: the test columns without ID and without columns constant on train."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorSelection":
        constant = X.columns[(X == X.iloc[0]).all()]
        self.columns_ = [c for c in X.columns if c != "ID" and c not in set(constant)]
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return X[self.columns_]


class FoldBlend(RegressorMixin, BaseEstimator):
    """Cells 61–89: seven LightGBM and two XGBoost 5-fold ensembles on log(1 + y), blended."""

    def __init__(self, num_leaves: int = 100, xgb_max_depth: int = 10,
                 random_state: int = 0) -> None:
        self.num_leaves = num_leaves
        self.xgb_max_depth = xgb_max_depth
        self.random_state = random_state

    def _folds(self, n: int) -> list[tuple[np.ndarray, np.ndarray]]:
        kf = KFold(n_splits=NR_SPLITS, shuffle=True, random_state=FOLD_SEED + self.random_state)
        return list(kf.split(np.zeros(n)))

    def _lgb(self, X: pd.DataFrame, y: np.ndarray, depth: int) -> list[lgb.Booster]:
        params = {**LGB_PARAMS, "num_leaves": self.num_leaves, "max_depth": depth,
                  **{k: v + self.random_state for k, v in LGB_DEFAULT_SEEDS.items()},
                  "num_threads": N_JOBS, "verbosity": -1}
        boosters = []
        for train_index, _ in self._folds(len(X)):
            train = lgb.Dataset(X.iloc[train_index], y[train_index], feature_name="auto")
            boosters.append(lgb.train(params, train, num_boost_round=400))
        return boosters

    def _xgb(self, X: pd.DataFrame, y: np.ndarray, rounds: int) -> list[xgb.Booster]:
        params = {**XGB_PARAMS, "max_depth": self.xgb_max_depth,
                  "random_state": XGB_SEED + self.random_state, "nthread": N_JOBS,
                  "verbosity": 0}
        boosters = []
        for train_index, val_index in self._folds(len(X)):
            train = xgb.DMatrix(X.iloc[train_index], y[train_index])
            val = xgb.DMatrix(X.iloc[val_index], y[val_index])
            boosters.append(xgb.train(params, train, rounds, evals=[(train, "train"), (val, "val")],
                                      maximize=False, early_stopping_rounds=60,
                                      verbose_eval=False))
        return boosters

    def fit(self, X: pd.DataFrame, y: Any) -> "FoldBlend":
        target = np.log(1 + np.asarray(y, dtype=float))
        self.lgb_ = [self._lgb(X, target, depth) for depth in LGB_DEPTHS]
        self.xgb8_ = self._xgb(X, target, 1000)
        importance = sorted(self.xgb8_[-1].get_fscore().items(), key=operator.itemgetter(1))
        self.best_2500_ = [x[0] for x in importance[::-1][:2500]]
        self.xgb9_ = self._xgb(X[self.best_2500_], target, 1500)
        return self

    @staticmethod
    def _fold_mean(boosters: list[Any], predict: Any) -> Any:
        total_preds: Any = 0
        for clf in boosters:
            total_preds += predict(clf) / NR_SPLITS
        return total_preds

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        l1, l2, l3, l4, l5, l6, l7 = (
            self._fold_mean(boosters, lambda clf: clf.predict(X)) for boosters in self.lgb_
        )

        def by_best(dtest: xgb.DMatrix) -> Any:
            return lambda clf: clf.predict(dtest, iteration_range=(0, clf.best_iteration + 1))

        x8 = self._fold_mean(self.xgb8_, by_best(xgb.DMatrix(X)))
        x9 = self._fold_mean(self.xgb9_, by_best(xgb.DMatrix(X[self.best_2500_])))
        sub_preds = 0.5*x9+0.5*(0.7*(0.75*(1.4*(1.6*l7-0.6*l6)-0.4*l5)+
                                     0.25*(-0.5*l1-0.5*l2-l3
                                           +3*l4))+0.3*x8)
        return np.asarray(np.exp(sub_preds)-1)


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    return Pipeline([("select", AuthorSelection()), ("model", FoldBlend())])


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
