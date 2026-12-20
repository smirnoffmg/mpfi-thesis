"""CES adapter: Kaggle kernel abhilashawasthi/stacking-starter (E70, 03.11.2026).

allstate-claims-severity: the loss of an insurance claim. The kernel's script
re-expressed as a scikit-learn Pipeline; the script itself is not executed. Line
numbers are those of stacking-starter.py.

  encode — training and test rows together without id and loss (l. 30–37); every
           column with 'cat' in its name replaced by its pd.factorize code with
           sort=True over all those rows (l. 41–43), as a float matrix (l. 47–48).
           Fitted on every row at once, training part first, as in `run`.
  model  — stacking (l. 50–173) on log(loss + 1) (l. 27): four shuffled folds
           (KFold, random_state SEED, l. 50); in each fold xgboost (colsample_bytree
           0.7, subsample 0.9, lr 0.075, depth 10, min_child_weight 1, gamma 0.005,
           500 rounds, seed SEED; l. 114–129), ExtraTreesRegressor (100 trees,
           max_features 0.5, depth 20, min_samples_leaf 2) and RandomForestRegressor
           (100 trees, max_features 0.2, depth 25, min_samples_leaf 2), random_state
           SEED (l. 98–112, 130–131), fitted on three folds; their out-of-fold
           predictions are the level-2 features, and on new rows the mean of the four
           fold models (l. 79–95, 133–143). Level 2: xgboost (colsample_bytree 0.75,
           subsample 0.9, lr 0.01, depth 10, min_child_weight 1, gamma 0.005, seed 0;
           l. 150–162) with as many rounds as xgb.cv (4 unstratified folds, seed SEED,
           up to 500 rounds, stopping after 25 on MAE) kept, minus one, as the author
           counts (l. 164–173); predictions exp(·) − 1 (l. 175–180).

SEED (17 in the script) is the run's model seed; the level-2 booster's own seed 0 is
the author's constant and stays. Not carried over: shape and head prints (l. 33, 45,
145), the CV prints (l. 137–139, 171; l. 168 takes the training MAE, print only), the
submission file (l. 178–183). n_jobs 16 of the forests → CES_N_JOBS; it does not change
the forests.

Today's libraries (20.10/7), as in the E71 check: sklearn.cross_validation.KFold(n,
n_folds) → model_selection.KFold(n_splits).split (the same folds); 'reg:linear' written
as 'reg:squarederror' (the same objective; the old name is a deprecated alias), 'silent'
dropped (unused by xgboost 3, it only muted logs); xgboost 3.4.1 defaults to hist trees.

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
MAE (the competition's), predictions are losses.
"""

import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "abhilashawasthi/stacking-starter"
COMPETITION = "allstate-claims-severity"
TASK = "regression"
TARGET = "loss"
METRIC = "mae"
MSS_COLUMNS = ("cat80", "cat79", "cat100")  # 20.10/4
# The base models and the level-2 booster are built inside the stacker; mpfi moves these by name (PPS).
MODEL_PARAMS = ("xgb_max_depth", "et_max_depth", "rf_max_depth")
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))
NFOLDS = 4
LEVEL2_SEED = 0


class AuthorEncode(BaseEstimator, TransformerMixin):
    """Lines 30–48 over every row given."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorEncode":
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        train_test = X.drop(columns=["id"]).reset_index(drop=True)
        for feat in [feat for feat in train_test.columns if 'cat' in feat]:
            train_test[feat] = pd.factorize(train_test[feat], sort=True)[0]
        return np.array(train_test)


class Stacker(RegressorMixin, BaseEstimator):
    """Lines 50–180: out-of-fold xgboost, extra trees and forest, stacked by xgboost."""

    def __init__(self, random_state: int = 17, xgb_max_depth: int = 10, et_max_depth: int = 20,
                 rf_max_depth: int = 25) -> None:
        self.random_state = random_state
        self.xgb_max_depth = xgb_max_depth
        self.et_max_depth = et_max_depth
        self.rf_max_depth = rf_max_depth

    def _level1(self) -> list[tuple[str, dict[str, Any]]]:
        seed = self.random_state
        return [
            ("xgb", {'seed': seed, 'colsample_bytree': 0.7, 'subsample': 0.9, 'learning_rate': 0.075,
                     'objective': 'reg:squarederror', 'max_depth': self.xgb_max_depth,
                     'num_parallel_tree': 1, 'min_child_weight': 1, 'eval_metric': 'mae',
                     'gamma': 0.005, 'nthread': N_JOBS}),
            ("et", {'n_jobs': N_JOBS, 'n_estimators': 100, 'max_features': 0.5,
                    'max_depth': self.et_max_depth, 'min_samples_leaf': 2, 'random_state': seed}),
            ("rf", {'n_jobs': N_JOBS, 'n_estimators': 100, 'max_features': 0.2,
                    'max_depth': self.rf_max_depth, 'min_samples_leaf': 2, 'random_state': seed}),
        ]

    @staticmethod
    def _fit_one(kind: str, params: dict[str, Any], x: np.ndarray, y: np.ndarray) -> Any:
        if kind == "xgb":
            return xgb.train(params, xgb.DMatrix(x, label=y), 500)
        model = ExtraTreesRegressor(**params) if kind == "et" else RandomForestRegressor(**params)
        return model.fit(x, y)

    @staticmethod
    def _predict_one(kind: str, model: Any, x: np.ndarray) -> np.ndarray:
        return model.predict(xgb.DMatrix(x)) if kind == "xgb" else model.predict(x)

    def fit(self, X: np.ndarray, y: Any) -> "Stacker":
        x_train = np.asarray(X)
        y_train = np.log(np.asarray(y, dtype=float) + 1)
        folds = list(KFold(n_splits=NFOLDS, shuffle=True, random_state=self.random_state).split(x_train))
        self.models_: list[tuple[str, list[Any]]] = []
        oof = []
        for kind, params in self._level1():
            oof_train = np.zeros((len(x_train),))
            fold_models = []
            for train_index, test_index in folds:
                model = self._fit_one(kind, params, x_train[train_index], y_train[train_index])
                oof_train[test_index] = self._predict_one(kind, model, x_train[test_index])
                fold_models.append(model)
            self.models_.append((kind, fold_models))
            oof.append(oof_train.reshape(-1, 1))
        dtrain = xgb.DMatrix(np.concatenate(oof, axis=1), label=y_train)
        params = {'seed': LEVEL2_SEED, 'colsample_bytree': 0.75, 'subsample': 0.9, 'learning_rate': 0.01,
                  'objective': 'reg:squarederror', 'max_depth': 10, 'num_parallel_tree': 1,
                  'min_child_weight': 1, 'gamma': 0.005, 'eval_metric': 'mae', 'nthread': N_JOBS}
        res = xgb.cv(params, dtrain, num_boost_round=500, nfold=NFOLDS, seed=self.random_state,
                     stratified=False, early_stopping_rounds=25, verbose_eval=False)
        self.best_nrounds_ = res.shape[0] - 1
        self.gbdt_ = xgb.train(params, dtrain, self.best_nrounds_)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        x = np.asarray(X)
        level2 = [np.mean([self._predict_one(kind, m, x) for m in models], axis=0).reshape(-1, 1)
                  for kind, models in self.models_]
        return np.exp(self.gbdt_.predict(xgb.DMatrix(np.concatenate(level2, axis=1)))) - 1


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    return Pipeline([("encode", AuthorEncode()), ("model", Stacker())])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    train, held = frame.loc[~test], frame.loc[test]
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    prepare, model = pipeline[:-1], pipeline.steps[-1][1]
    features = prepare.fit_transform(pd.concat([train, held]).drop(columns=[TARGET]))
    model.fit(features[:len(train)], train[TARGET].to_numpy())
    predicted = model.predict(features[len(train):])
    metric = float(mean_absolute_error(held[TARGET], predicted))
    return RunResult(metric, held.index.to_numpy(), predicted)
