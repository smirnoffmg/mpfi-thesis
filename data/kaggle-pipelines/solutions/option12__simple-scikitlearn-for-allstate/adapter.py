"""CES adapter: Kaggle kernel option12/simple-scikitlearn-for-allstate (E70, 03.11.2026).

allstate-claims-severity: the loss of an insurance claim. The notebook's XGBoost model
re-expressed as a scikit-learn Pipeline; the notebook is not executed. Cell numbers are
those of simple-scikitlearn-for-allstate.ipynb.

  encode — training and test rows together (cell 11); every column whose name holds
           'cat' coded by pd.factorize(sort=True) over all those rows (cells 3, 12);
           id dropped, gaps filled with 0 (cells 15, 26; there are none). Fitted on
           every row at once, training part first, as in `run`.
  scale  — MinMaxScaler fitted on the rows it is given: the training rows when the
           model is fitted (cell 17), the test rows on their own when it predicts
           (cell 26 builds a new scaler on test_X) — kept.
  model  — the author's xgbfit (cell 3): xgb.cv with 4 folds (seed 42, unstratified),
           up to 750 rounds, stopping after 15 on MAE; then xgb.train for
           res.shape[0] − 1 rounds (one fewer than the best, as written) with
           colsample_bytree and subsample 0.7, lr 0.075, depth 6, min_child_weight 1,
           squared error, seed 0; fitted on the whole training part (cell 24) and
           predicting the test rows (cells 26, 28).

What is carried over is the XGBoost submission of cell 28 (result_submission_xgb.csv):
the author writes under it that XGBoost "gets a higher score on its own" than the
average (21.10/1, the model the author named). The stacking section (cells 30–32)
means to overwrite that file but has no valid prediction to write: cell 31 trains a
booster on the 130 features plus the linear regression's prediction, and cell 32 hands
it a matrix of that one prediction column alone (today's xgboost predicts from it
without complaint; nothing of the author's design is left in such a prediction).

Not carried over: EDA, plots and the unseen-category check (cells 7–9, 13), the
validation split of cell 17 with linear regression, random forest and XGBoost on it
(cells 18–21; it reports, the submission does not use it), the refit linear regression and random
forest and their summed submission (cells 23, 26, 27: result_submission.csv adds the
two predictions and never divides), the stacking attempt (cells 30–32).

Today's xgboost (20.10/7): 'reg:linear' is 'reg:squarederror', 'silent' is gone
(verbosity 0), as in the E71 check. The author's seed is 0; here the run's model
seed; the fold seed of xgb.cv stays the author's 42.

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
from sklearn.metrics import mean_absolute_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "option12/simple-scikitlearn-for-allstate"
COMPETITION = "allstate-claims-severity"
TASK = "regression"
TARGET = "loss"
METRIC = "mae"
MSS_COLUMNS = ("cat80", "cat79", "cat100")  # 20.10/4
# The XGBoost settings live inside the wrapper; mpfi moves them by name (PPS).
MODEL_PARAMS = ("max_depth", "min_child_weight")
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))


class AuthorEncode(BaseEstimator, TransformerMixin):
    """Cells 11–15 and 26 over every row given."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorEncode":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        data = X.copy()
        for feat in [feat for feat in data.columns if 'cat' in feat]:
            data[feat] = pd.factorize(data[feat], sort=True)[0]
        return data.drop(columns=['id']).fillna(value=0)


class OwnMinMax(BaseEstimator, TransformerMixin):
    """Cells 17 and 26: a MinMaxScaler fitted on whatever rows it scales."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "OwnMinMax":
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        return MinMaxScaler().fit_transform(X)


class CvSizedXGB(RegressorMixin, BaseEstimator):
    """Cell 3, xgbfit: the number of rounds from xgb.cv, then one booster on all rows."""

    def __init__(self, random_state: int = 0, max_depth: int = 6, min_child_weight: int = 1,
                 cv_seed: int = 42) -> None:
        self.random_state = random_state
        self.max_depth = max_depth
        self.min_child_weight = min_child_weight
        self.cv_seed = cv_seed

    def fit(self, X: Any, y: Any) -> "CvSizedXGB":
        dtrain = xgb.DMatrix(X, label=np.asarray(y))
        xgb_params = {
            'seed': self.random_state,
            'colsample_bytree': 0.7,
            'verbosity': 0,
            'subsample': 0.7,
            'learning_rate': 0.075,
            'objective': 'reg:squarederror',
            'max_depth': self.max_depth,
            'num_parallel_tree': 1,
            'min_child_weight': self.min_child_weight,
            'eval_metric': 'mae',
            'nthread': N_JOBS,
        }
        res = xgb.cv(xgb_params, dtrain, num_boost_round=750, nfold=4, seed=self.cv_seed,
                     stratified=False, early_stopping_rounds=15, verbose_eval=False,
                     show_stdv=True, maximize=False)
        self.best_nrounds_ = res.shape[0] - 1
        self.booster_ = xgb.train(xgb_params, dtrain, self.best_nrounds_)
        return self

    def predict(self, X: Any) -> np.ndarray:
        return self.booster_.predict(xgb.DMatrix(X))


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    return Pipeline([("encode", AuthorEncode()), ("scale", OwnMinMax()), ("model", CvSizedXGB())])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    train, held = frame.loc[~test], frame.loc[test]
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    prepare, rest = pipeline[:1], pipeline[1:]
    features = prepare.fit_transform(pd.concat([train, held]).drop(columns=[TARGET]))
    rest.fit(features.iloc[:len(train)], train[TARGET].to_numpy())
    predicted = rest.predict(features.iloc[len(train):])
    metric = float(mean_absolute_error(held[TARGET], predicted))
    return RunResult(metric, held.index.to_numpy(), predicted)
