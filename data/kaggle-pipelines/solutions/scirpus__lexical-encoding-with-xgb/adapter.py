"""CES adapter: Kaggle kernel scirpus/lexical-encoding-with-xgb (E70, 05.11.2026).

allstate-claims-severity: the loss of an insurance claim. The kernel's script
re-expressed as a scikit-learn Pipeline; the script itself is not executed. Line
numbers are those of lexical-encoding-with-xgb.py.

  features — over the training and test rows together (l. 40–54, 62–73): numeric
             columns whose skew on the training rows exceeds 0.25 shifted by one and
             Box-Cox transformed with one lambda for all rows (l. 45–53); every
             categorical value coded as a base-26 number of its letters (l. 14–22,
             65–66), a value longer than two letters stops the run (l. 17–19: the
             author prints and exits, here ValueError so a CES worker fails instead of
             exiting with status 0); numeric columns standardised (l. 68–70). Fitted on
             every row at once, training part first (`first_part` rows). The coding is
             computed once per distinct value instead of per row; the numbers are the same.
  model    — one xgboost booster (kfolds = 1, l. 111, 139–150): fair loss with c 2 as the
             objective (l. 25–31), lr 0.03, depth 12, min_child_weight 100, subsample and
             colsample_bytree 0.7, seed 0 (l. 77–87), 350 rounds (l. 109) with early
             stopping after 25 rounds on MAE of the training rows themselves (the
             watchlist's 'eval' is dtrain, l. 144), trained on log(loss + 200) (l. 67) and
             predicting exp(·) − 200 at its best iteration (l. 149–150, 167).

Not transferred: the commented-out xgb.cv (l. 89–107) and the k-fold branch (l. 112–138,
dead with kfolds = 1); the printed skew and losses; the submission file (l. 158–168).

Today's xgboost (20.10/7): custom_metric for the author's feval, iteration_range for
best_ntree_limit — as in the E71 check.

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
MAE (the competition's), predictions are losses.
"""

import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.stats import boxcox, skew
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin
from sklearn.metrics import mean_absolute_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "scirpus/lexical-encoding-with-xgb"
COMPETITION = "allstate-claims-severity"
TASK = "regression"
TARGET = "loss"
METRIC = "mae"
MSS_COLUMNS = ("cat80", "cat79", "cat100")  # 20.10/4
# The XGBoost settings live inside the wrapper; mpfi moves them by name (PPS).
MODEL_PARAMS = ("max_depth", "min_child_weight")
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))
SHIFT = 200
FAIR_CONSTANT = 2
BEST_NROUNDS = 350


def encode(charcode: str) -> int:
    r = 0
    ln = len(charcode)
    if ln > 2:
        raise ValueError("Error: Expected Maximum of Two Characters!")
    for i in range(ln):
        r += (ord(charcode[i]) - ord('A') + 1) * 26 ** (ln - i - 1)
    return r


def _encoded(column: pd.Series) -> pd.Series:
    codes = {value: encode(value) for value in column.unique()}
    return column.map(codes)


def logregobj(preds: np.ndarray, dtrain: xgb.DMatrix) -> tuple[np.ndarray, np.ndarray]:
    labels = dtrain.get_label()
    con = FAIR_CONSTANT
    x = preds - labels
    grad = con * x / (np.abs(x) + con)
    hess = con ** 2 / (np.abs(x) + con) ** 2
    return grad, hess


def xg_eval_mae(yhat: np.ndarray, dtrain: xgb.DMatrix) -> tuple[str, float]:
    y = dtrain.get_label()
    return 'mae', mean_absolute_error(np.exp(y) - SHIFT, np.exp(yhat) - SHIFT)


class AuthorFeatures(BaseEstimator, TransformerMixin):
    """Lines 40–73 over every row; skew is judged on the first `first_part` rows."""

    def __init__(self, first_part: int = 0) -> None:
        self.first_part = first_part

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorFeatures":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        train_test = X.reset_index(drop=True).copy()
        numeric_feats = [x for x in train_test.columns[1:] if 'cont' in x]
        cats = [x for x in train_test.columns[1:] if 'cat' in x]
        cut = self.first_part or len(train_test)
        skewed = train_test.iloc[:cut][numeric_feats].apply(lambda x: skew(x.dropna()))
        for feats in skewed[skewed > 0.25].index:
            train_test[feats] = train_test[feats] + 1
            train_test[feats], _ = boxcox(train_test[feats])
        for col in cats:
            train_test[col] = _encoded(train_test[col])
        train_test[numeric_feats] = StandardScaler().fit_transform(train_test[numeric_feats].values)
        return train_test.drop(columns=['id'])


class FairBooster(RegressorMixin, BaseEstimator):
    """Lines 77–87, 109, 139–150: one booster, early stopping on its own training rows."""

    def __init__(self, random_state: int = 0, max_depth: int = 12, min_child_weight: int = 100) -> None:
        self.random_state = random_state
        self.max_depth = max_depth
        self.min_child_weight = min_child_weight

    def fit(self, X: pd.DataFrame, y: Any) -> "FairBooster":
        params = {'seed': self.random_state, 'colsample_bytree': 0.7, 'silent': 1, 'subsample': 0.7,
                  'learning_rate': 0.03, 'objective': 'reg:linear', 'max_depth': self.max_depth,
                  'min_child_weight': self.min_child_weight, 'booster': 'gbtree', 'nthread': N_JOBS}
        dtrain = xgb.DMatrix(X.to_numpy(), label=np.log(np.asarray(y) + SHIFT))
        self.booster_ = xgb.train(params, dtrain, BEST_NROUNDS, [(dtrain, 'train'), (dtrain, 'eval')],
                                  obj=logregobj, custom_metric=xg_eval_mae, maximize=False,
                                  verbose_eval=False, early_stopping_rounds=25)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        dtest = xgb.DMatrix(X.to_numpy())
        raw = self.booster_.predict(dtest, iteration_range=(0, self.booster_.best_iteration + 1))
        return np.exp(raw) - SHIFT


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    return Pipeline([("features", AuthorFeatures()), ("model", FairBooster())])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    train, held = frame.loc[~test], frame.loc[test]
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    if "features" in pipeline.named_steps:
        pipeline.set_params(features__first_part=len(train))
    prepare, model = pipeline[:-1], pipeline.steps[-1][1]
    features = prepare.fit_transform(pd.concat([train, held]).drop(columns=[TARGET]))
    model.fit(features.iloc[:len(train)], train[TARGET].to_numpy())
    predicted = model.predict(features.iloc[len(train):])
    return RunResult(float(mean_absolute_error(held[TARGET], predicted)), held.index.to_numpy(), predicted)
