"""CES adapter: Kaggle kernel misfyre/encoding-feature-comb-modkzs-1108-72665 (E70, 20.10.2026).

allstate-claims-severity: the loss of an insurance claim. The kernel's script
re-expressed as a scikit-learn Pipeline; the script itself is not executed. Line
numbers are those of encoding-feature-comb-modkzs-1108-72665.py.

  features — over the training and test rows together (l. 53–80): numeric columns whose
             skew on the training rows exceeds 0.25 shifted by one and Box-Cox
             transformed with one lambda for all rows (l. 37–47); the 595 pairs of 35
             listed categorical columns concatenated and coded (l. 61–65); every
             categorical value coded as a base-26 number of its letters (l. 21–26,
             69–72) — the pairs a second time, over the digits of their first code;
             numeric columns standardised (l. 76–78). Fitted on every row at once,
             training part first (`first_part` rows). The coding is computed once per
             distinct value instead of per row; the numbers are the same.
  model    — the mean over ten unshuffled folds of xgboost (fair loss with c 2 as the
             objective, lr 0.03, depth 12, min_child_weight 100, subsample and
             colsample_bytree 0.7, seed 0), each trained on nine folds until the
             validation MAE stops improving for 50 rounds, on log(loss + 200), and
             predicting exp(·) − 200 at its best iteration (l. 84–144).

Today's xgboost and scikit-learn (20.10/7): KFold(n_splits).split, custom_metric for
the author's feval, iteration_range for best_ntree_limit — as in the E71 check.

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
MAE (the competition's), predictions are losses.
"""

import itertools
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.stats import boxcox, skew
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "misfyre/encoding-feature-comb-modkzs-1108-72665"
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
COMB_FEATURE = ('cat80,cat87,cat57,cat12,cat79,cat10,cat7,cat89,cat2,cat72,'
                'cat81,cat11,cat1,cat13,cat9,cat3,cat16,cat90,cat23,cat36,'
                'cat73,cat103,cat40,cat28,cat111,cat6,cat76,cat50,cat5,'
                'cat4,cat14,cat38,cat24,cat82,cat25').split(',')


def encode(charcode: Any) -> int:
    r = 0
    ln = len(str(charcode))
    for i in range(ln):
        r += (ord(str(charcode)[i]) - ord('A') + 1) * 26 ** (ln - i - 1)
    return r


def _encoded(column: pd.Series) -> pd.Series:
    codes = {value: encode(value) for value in column.unique()}
    return column.map(codes)


def fair_obj(preds: np.ndarray, dtrain: xgb.DMatrix) -> tuple[np.ndarray, np.ndarray]:
    labels = dtrain.get_label()
    x = preds - labels
    den = abs(x) + FAIR_CONSTANT
    grad = FAIR_CONSTANT * x / den
    hess = FAIR_CONSTANT * FAIR_CONSTANT / (den * den)
    return grad, hess


def xg_eval_mae(yhat: np.ndarray, dtrain: xgb.DMatrix) -> tuple[str, float]:
    y = dtrain.get_label()
    return 'mae', mean_absolute_error(np.exp(y) - SHIFT, np.exp(yhat) - SHIFT)


class AuthorFeatures(BaseEstimator, TransformerMixin):
    """Lines 37–80 over every row; skew is judged on the first `first_part` rows."""

    def __init__(self, first_part: int = 0) -> None:
        self.first_part = first_part

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorFeatures":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        train_test = X.reset_index(drop=True).copy()
        numeric_feats = [x for x in train_test.columns[1:] if 'cont' in x]
        cut = self.first_part or len(train_test)
        skewed = train_test.iloc[:cut][numeric_feats].apply(lambda x: skew(x.dropna()))
        for feats in skewed[skewed > 0.25].index:
            train_test[feats] = train_test[feats] + 1
            train_test[feats], _ = boxcox(train_test[feats])
        pairs = {}
        for first, second in itertools.combinations(COMB_FEATURE, 2):
            pairs[first + "_" + second] = _encoded(train_test[first].astype(str) + train_test[second].astype(str))
        train_test = pd.concat([train_test, pd.DataFrame(pairs)], axis=1)
        # The pairs are coded when made (l. 65) and again with every 'cat' column (l. 69–72),
        # the second time as the digits of their first code; kept.
        for col in [x for x in train_test.columns[1:] if 'cat' in x]:
            train_test[col] = _encoded(train_test[col])
        train_test[numeric_feats] = StandardScaler().fit_transform(train_test[numeric_feats].values)
        return train_test.drop(columns=['id'])


class FoldAverageFair(RegressorMixin, BaseEstimator):
    """Lines 84–144: ten fold models with the fair objective, predictions averaged."""

    def __init__(self, n_folds: int = 10, random_state: int = 0, max_depth: int = 12,
                 min_child_weight: int = 100) -> None:
        self.n_folds = n_folds
        self.random_state = random_state
        self.max_depth = max_depth
        self.min_child_weight = min_child_weight

    def fit(self, X: pd.DataFrame, y: Any) -> "FoldAverageFair":
        train_y = pd.Series(np.log(np.asarray(y) + SHIFT))
        params = {'seed': self.random_state, 'colsample_bytree': 0.7, 'silent': 1, 'subsample': 0.7,
                  'learning_rate': 0.03, 'objective': 'reg:linear', 'max_depth': self.max_depth,
                  'min_child_weight': self.min_child_weight, 'booster': 'gbtree', 'nthread': N_JOBS}
        self.models_ = []
        for train_index, test_index in KFold(n_splits=self.n_folds).split(X):
            d_train = xgb.DMatrix(X.iloc[train_index], label=train_y.iloc[train_index])
            d_valid = xgb.DMatrix(X.iloc[test_index], label=train_y.iloc[test_index])
            clf = xgb.train(params, d_train, 100000, [(d_train, 'train'), (d_valid, 'eval')],
                            early_stopping_rounds=50, obj=fair_obj, custom_metric=xg_eval_mae,
                            verbose_eval=False)
            self.models_.append(clf)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        d_test = xgb.DMatrix(X)
        preds = [np.exp(m.predict(d_test, iteration_range=(0, m.best_iteration + 1))) - SHIFT
                 for m in self.models_]
        return np.sum(preds, axis=0) / self.n_folds


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    return Pipeline([("features", AuthorFeatures()), ("model", FoldAverageFair())])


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
