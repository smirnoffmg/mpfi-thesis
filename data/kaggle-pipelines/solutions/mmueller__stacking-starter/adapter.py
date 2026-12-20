"""CES adapter: Kaggle kernel mmueller/stacking-starter (E70, 03.11.2026).

allstate-claims-severity: the loss of an insurance claim. The kernel's script
re-expressed as a scikit-learn Pipeline; the script itself is not executed. Line numbers
are those of stacking-starter.py.

  encode — training and test rows together without id and loss (l. 25–36); every
           column with "cat" in its name replaced by pd.factorize(sort=True) codes over
           all those rows (l. 38–40). Fitted on every row at once, training part first,
           as in `run`; the matrix goes to the model as a float array (l. 44–45).
  model  — out-of-fold stacking on 4 shuffled folds (KFold, random_state SEED, l. 47) of
           three models, each fitted on the log of the loss of three folds and
           predicting exp; its test prediction is the mean over the four fits
           (l. 50–92): xgb.train(colsample_bytree 0.7, subsample 0.7, eta 0.075,
           reg:linear, max_depth 7, min_child_weight 1, 350 rounds, seed SEED;
           l. 111–123), ExtraTreesRegressor(100 trees, max_features 0.5, max_depth 12,
           min_samples_leaf 2; l. 95–101), RandomForestRegressor(100 trees, max_features
           0.2, max_depth 8, min_samples_leaf 2; l. 103–109), both random_state SEED;
           then the second level on the three out-of-fold columns (l. 136–175):
           xgb.cv(colsample_bytree 0.8, subsample 0.6, eta 0.01, reg:linear, max_depth 4,
           seed 0; 500 rounds, 4 folds, seed SEED, not stratified, early stopping after 25
           on the author's MAE of exp) picks the number of rounds as the length of its
           table minus one (l. 165–167), xgb.train with that many rounds predicts exp of
           the log loss.

Not carried over: prints of shapes, heads and CV scores (l. 34, 42, 128–130, 134, 171),
the submission file (l. 175–177).

Seeds: the author's SEED (0) seeds the folds, the three first-level models and xgb.cv;
the second level's xgb_params carry a literal seed 0. Here the run's model seed takes
all of these places. Today's libraries (20.10/7): KFold comes from model_selection
(same shuffle of the indices as cross_validation.KFold); xgboost 3.4.1 ignores
`silent` and keeps `reg:linear` as an alias of reg:squarederror; the second level
calls xgb.cv with the author's arguments, `feval` renamed `custom_metric` (xgboost 3 removed
`feval`; the function receives the same predictions and DMatrix), so it behaves as the E71
original does in this environment (the built-in and the author's metric are both named
"mae", so the cv table interleaves them; its length minus one is still the best
iteration). The author leaves the thread count to the libraries; here CES_N_JOBS.

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
MAE (the competition's), predictions are losses.
"""

import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin, clone
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "mmueller/stacking-starter"
COMPETITION = "allstate-claims-severity"
TASK = "regression"
TARGET = "loss"
METRIC = "mae"
MSS_COLUMNS = ("cat80", "cat79", "cat100")  # 20.10/4
# The boosters live inside the stack as parameter dicts; mpfi moves these by name (PPS).
MODEL_PARAMS = ("xgb_rounds", "et__max_depth", "rf__max_depth")
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))

XGB_PARAMS = {
    'colsample_bytree': 0.7,
    'silent': 1,
    'subsample': 0.7,
    'learning_rate': 0.075,
    'objective': 'reg:linear',
    'max_depth': 7,
    'num_parallel_tree': 1,
    'min_child_weight': 1,
    'eval_metric': 'mae',
}
STACKER_PARAMS = {
    'colsample_bytree': 0.8,
    'silent': 1,
    'subsample': 0.6,
    'learning_rate': 0.01,
    'objective': 'reg:linear',
    'max_depth': 4,
    'num_parallel_tree': 1,
    'min_child_weight': 1,
    'eval_metric': 'mae',
}


class AuthorFactorize(BaseEstimator, TransformerMixin):
    """Lines 25–45 over every row given."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorFactorize":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.drop(columns=["id"]).reset_index(drop=True)
        for feat in [f for f in df.columns if 'cat' in f]:
            df[feat] = pd.factorize(df[feat], sort=True)[0]
        return df


def _xg_eval_mae(yhat: np.ndarray, dtrain: xgb.DMatrix) -> tuple[str, float]:
    y = dtrain.get_label()
    return 'mae', float(mean_absolute_error(np.exp(y), np.exp(yhat)))


class StackingStarter(RegressorMixin, BaseEstimator):
    """Lines 47–175: out-of-fold XGBoost, ExtraTrees and RandomForest, XGBoost on top."""

    def __init__(self, et: Any = None, rf: Any = None, xgb_rounds: int = 350,
                 n_folds: int = 4, random_state: int = 0) -> None:
        self.et = et
        self.rf = rf
        self.xgb_rounds = xgb_rounds
        self.n_folds = n_folds
        self.random_state = random_state

    def _base_fit(self, name: str, x: np.ndarray, y_log: np.ndarray) -> Any:
        if name == "xg":
            params = {**XGB_PARAMS, 'seed': self.random_state, 'nthread': N_JOBS}
            return xgb.train(params, xgb.DMatrix(x, label=y_log), self.xgb_rounds)
        model = clone(self.et if name == "et" else self.rf).set_params(random_state=self.random_state)
        return model.fit(x, y_log)

    @staticmethod
    def _base_predict(name: str, model: Any, x: np.ndarray) -> np.ndarray:
        if name == "xg":
            return np.exp(model.predict(xgb.DMatrix(x)))
        return np.exp(model.predict(x))

    def fit(self, X: Any, y: Any) -> "StackingStarter":
        x_train, y_train = np.array(X), np.asarray(y)
        kf = list(KFold(n_splits=self.n_folds, shuffle=True, random_state=self.random_state).split(x_train))
        self.fitted_: dict[str, list[Any]] = {}
        columns = []
        for name in ("xg", "et", "rf"):
            oof_train = np.zeros((x_train.shape[0],))
            self.fitted_[name] = []
            for train_index, test_index in kf:
                model = self._base_fit(name, x_train[train_index], np.log(y_train[train_index]))
                oof_train[test_index] = self._base_predict(name, model, x_train[test_index])
                self.fitted_[name].append(model)
            columns.append(oof_train.reshape(-1, 1))
        dtrain = xgb.DMatrix(np.concatenate(columns, axis=1), label=np.log(y_train))
        params = {**STACKER_PARAMS, 'seed': self.random_state, 'nthread': N_JOBS}
        res = xgb.cv(params, dtrain, num_boost_round=500, nfold=4, seed=self.random_state,
                     stratified=False, early_stopping_rounds=25, verbose_eval=False,
                     show_stdv=True, custom_metric=_xg_eval_mae, maximize=False)
        self.best_nrounds_ = res.shape[0] - 1
        self.gbdt_ = xgb.train(params, dtrain, self.best_nrounds_)
        return self

    def _level_one(self, X: Any) -> np.ndarray:
        x_test = np.array(X)
        columns = []
        for name in ("xg", "et", "rf"):
            oof_test_skf = np.empty((self.n_folds, x_test.shape[0]))
            for i, model in enumerate(self.fitted_[name]):
                oof_test_skf[i, :] = self._base_predict(name, model, x_test)
            columns.append(oof_test_skf.mean(axis=0).reshape(-1, 1))
        return np.concatenate(columns, axis=1)

    def predict(self, X: Any) -> np.ndarray:
        return np.exp(self.gbdt_.predict(xgb.DMatrix(self._level_one(X))))


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    et = ExtraTreesRegressor(n_jobs=N_JOBS, n_estimators=100, max_features=0.5, max_depth=12,
                             min_samples_leaf=2, random_state=0)
    rf = RandomForestRegressor(n_jobs=N_JOBS, n_estimators=100, max_features=0.2, max_depth=8,
                               min_samples_leaf=2, random_state=0)
    return Pipeline([("encode", AuthorFactorize()), ("model", StackingStarter(et=et, rf=rf))])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    train, held = frame.loc[~test], frame.loc[test]
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    prepare, model = pipeline[:-1], pipeline.steps[-1][1]
    features = prepare.fit_transform(pd.concat([train, held]).drop(columns=[TARGET]))
    model.fit(features.iloc[:len(train)], train[TARGET].to_numpy())
    predicted = model.predict(features.iloc[len(train):])
    metric = float(mean_absolute_error(held[TARGET], predicted))
    return RunResult(metric, held.index.to_numpy(), predicted)
