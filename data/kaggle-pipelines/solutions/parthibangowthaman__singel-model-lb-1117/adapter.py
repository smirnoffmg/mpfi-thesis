"""CES adapter: Kaggle kernel parthibangowthaman/singel-model-lb-1117 (E70, 05.11.2026).

allstate-claims-severity: the loss of an insurance claim. The kernel's script
re-expressed as a scikit-learn Pipeline; the script itself is not executed. Line
numbers are those of original/singel-model-lb-1117.py (based on Faron's stacking
starter, l. 3–4).

  features — over the training and test rows together (l. 45–82): the id kept as an
             ordered categorical to restore the row order (l. 48); every 'cat' column
             made a categorical over its distinct values in sorted order and coded by
             pd.factorize(sort=True), the frame re-sorted by that column each time
             (l. 51–56), then sorted back by id (l. 59); cont1, 4, 5, 8, 10, 11, 12
             min-max scaled over all rows and square-rooted (l. 64–70); cont6, 7, 9, 13
             min-max scaled and log(· + 0.1) (l. 72–75); cont14 shifted by 0.179722,
             cut at 0, divided by 0.665122 and raised to 0.25 (l. 76); id dropped, the
             rest as a float matrix (l. 80–82). Fitted on every row at once, training
             part first, as in `run`, as the author concatenates train and test.
  model    — five xgboost boosters, one per fold of KFold(5, shuffle, random_state 1)
             over the training rows (l. 89), each trained 493 rounds (l. 143) on
             log(loss) (l. 41) with colsample_bytree 0.3085, subsample 0.993, eta 0.1,
             gamma 0.529, depth 7, min_child_weight 4.2922, objective reg:linear,
             eval_metric mae (l. 127–138), seed = the run's model seed (the author's
             SEED 1, l. 23, 96, 146); the test prediction is the mean of the five
             fold predictions (l. 120–122), exp(·) (l. 150).

Not carried over: the out-of-fold predictions of the training rows and the printed
XGB-CV MAE on the log scale (l. 119, 148) — they never reach the submission; the
file write (l. 152). The fold seed 1 is the author's and stays fixed; only the
booster seed takes the run's seed.

Today's libraries (20.10/7), the same in the E71 check: sklearn.model_selection.KFold
for sklearn.cross_validation.KFold, the target as an array (pandas 3 has no
Series.ravel), reg:linear accepted by xgboost 3.4.1 with a deprecation warning.
As in the author's code, a missing value in a 'cat' column makes the sort key
str.lower raise (l. 53).

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
MAE (the competition's), predictions are losses.
"""

import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn import preprocessing
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "parthibangowthaman/singel-model-lb-1117"
COMPETITION = "allstate-claims-severity"
TASK = "regression"
TARGET = "loss"
METRIC = "mae"
MSS_COLUMNS = ("cat80", "cat79", "cat100")  # 20.10/4
# The XGBoost settings live inside the wrapper; mpfi moves them by name (PPS).
MODEL_PARAMS = ("max_depth", "min_child_weight")
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))
ID = "id"
NFOLDS = 5
FOLD_SEED = 1
NROUNDS = 493
SQRT_COLUMNS = ("cont1", "cont4", "cont5", "cont8", "cont10", "cont11", "cont12")
LOG_COLUMNS = ("cont6", "cont7", "cont9", "cont13")


class AuthorFeatures(BaseEstimator, TransformerMixin):
    """Lines 45–82 over every row given."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorFeatures":
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        train_test = X.reset_index(drop=True).copy()
        train_test[ID] = pd.Categorical(train_test[ID], train_test[ID].values.tolist())
        cats = [feat for feat in X.columns if 'cat' in feat]
        for cat in cats:
            sorting_list = np.unique(sorted(train_test[cat], key=lambda x: (str.lower(x), x)))
            train_test[cat] = pd.Categorical(train_test[cat], sorting_list)
            train_test = train_test.sort_values(cat)
            train_test[cat] = pd.factorize(train_test[cat], sort=True)[0]
        train_test = train_test.sort_values(ID)
        for column in SQRT_COLUMNS:
            train_test[column] = np.sqrt(preprocessing.minmax_scale(train_test[column]))
        for column in LOG_COLUMNS:
            train_test[column] = np.log(preprocessing.minmax_scale(train_test[column]) + 0000.1)
        train_test["cont14"] = (np.maximum(train_test["cont14"] - 0.179722, 0) / 0.665122) ** 0.25
        train_test = train_test.drop([ID], axis=1)
        return np.array(train_test)


class FoldAverageXgb(RegressorMixin, BaseEstimator):
    """Lines 89–150: five fold boosters on log(loss), their test predictions averaged."""

    def __init__(self, random_state: int = 1, max_depth: int = 7,
                 min_child_weight: float = 4.2922) -> None:
        self.random_state = random_state
        self.max_depth = max_depth
        self.min_child_weight = min_child_weight

    def fit(self, X: np.ndarray, y: Any) -> "FoldAverageXgb":
        y_train = np.log(np.asarray(y, dtype=float)).ravel()
        params = {
            'seed': self.random_state,
            'colsample_bytree': 0.3085,
            'subsample': 0.9930,
            'eta': 0.1,
            'gamma': 0.5290,
            'booster': 'gbtree',
            'objective': 'reg:linear',
            'max_depth': self.max_depth,
            'min_child_weight': self.min_child_weight,
            'eval_metric': 'mae',
            'nthread': N_JOBS,
        }
        kf = KFold(n_splits=NFOLDS, shuffle=True, random_state=FOLD_SEED)
        self.models_ = []
        for train_index, _ in kf.split(X):
            dtrain = xgb.DMatrix(X[train_index], label=y_train[train_index])
            self.models_.append(xgb.train(params, dtrain, NROUNDS))
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        fold_predictions = np.empty((NFOLDS, X.shape[0]))
        for i, model in enumerate(self.models_):
            fold_predictions[i, :] = model.predict(xgb.DMatrix(X))
        return np.exp(fold_predictions.mean(axis=0))


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    return Pipeline([("features", AuthorFeatures()), ("model", FoldAverageXgb())])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    train, held = frame.loc[~test], frame.loc[test]
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    prepare, model = pipeline[:-1], pipeline.steps[-1][1]
    features = prepare.fit_transform(pd.concat([train, held]).drop(columns=[TARGET]))
    model.fit(features[:len(train)], train[TARGET].to_numpy())
    predicted = model.predict(features[len(train):])
    return RunResult(float(mean_absolute_error(held[TARGET], predicted)), held.index.to_numpy(), predicted)
