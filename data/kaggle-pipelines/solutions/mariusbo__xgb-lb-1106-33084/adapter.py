"""CES adapter: Kaggle kernel mariusbo/xgb-lb-1106-33084 (E70, 01.11.2026).

allstate-claims-severity: the loss of an insurance claim. The kernel's script
re-expressed as a scikit-learn Pipeline; the script itself is not executed. Line
numbers are those of xgb-lb-1106-33084.py.

  features — over the training and test rows together (l. 59–116): numeric columns whose
             skew on the training rows exceeds 0.25 shifted by one and Box-Cox
             transformed with one lambda for all rows (l. 39–50); in every text column
             whose number of distinct values differs between training and test, the
             values found in only one of the two parts set to missing (l. 63–80, the
             test part's values decide too, as the author compares with test.csv);
             cont1, 4, 5, 8, 10, 11, 12 as the square root of their min-max scaling,
             cont6, 7, 9, 13 as log(min-max + 0.1), cont14 as
             (max(x − 0.179722, 0) / 0.665122)^0.25 (l. 82–95); the 595 pairs of 35
             listed categorical columns concatenated and coded as base-26 numbers of
             their letters (l. 19–24, 98–102) — a pair with a missing half is missing
             and is coded as the letters of "nan", as the author's apply does; the 116
             original categorical columns coded the same way (l. 105–107); numeric
             columns standardised (l. 111–113). Fitted on every row at once, training
             part first (`first_part` rows). The coding is computed once per distinct
             value instead of per row; the numbers are the same.
  model    — the mean over ten unshuffled folds of xgboost (fair loss with c 0.7 as the
             objective, l. 26–33; lr 0.03, depth 12, min_child_weight 100, subsample and
             colsample_bytree 0.7, seed 0), each trained on nine folds until the
             validation MAE of exp(·) − 200 stops improving for 50 rounds (l. 35–38), on
             log(loss + 200), and predicting exp(·) − 200 at its best iteration
             (l. 121–179).

Not carried over: the printed column names and statistics, the per-fold eval-MAE
(l. 168 drops the shift; only printed), the unused n_rounds (l. 182) and the
submission file (l. 184–195).

Today's xgboost and scikit-learn (20.10/7): KFold(n_splits).split, custom_metric for
the author's feval, iteration_range for best_ntree_limit — as in the E71 check. pandas 3
reads the text columns as str; the author's select_dtypes(include=['object']) (l. 64)
still selects them there, so the text columns of l. 64 are taken by type.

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
from sklearn import preprocessing
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "mariusbo/xgb-lb-1106-33084"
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
FAIR_CONSTANT = 0.7
COMB_FEATURE = ('cat80,cat87,cat57,cat12,cat79,cat10,cat7,cat89,cat2,cat72,'
                'cat81,cat11,cat1,cat13,cat9,cat3,cat16,cat90,cat23,cat36,'
                'cat73,cat103,cat40,cat28,cat111,cat6,cat76,cat50,cat5,'
                'cat4,cat14,cat38,cat24,cat82,cat25').split(',')
SQRT_COLUMNS = ("cont1", "cont4", "cont5", "cont8", "cont10", "cont11", "cont12")
LOG_COLUMNS = ("cont6", "cont7", "cont9", "cont13")


def encode(charcode: Any) -> int:
    r = 0
    ln = len(str(charcode))
    for i in range(ln):
        r += (ord(str(charcode)[i]) - ord('A') + 1) * 26 ** (ln - i - 1)
    return r


def _encoded(column: pd.Series) -> pd.Series:
    codes = {value: encode(value) for value in column.dropna().unique()}
    # The author's apply hands a missing value to encode as a float, which codes "nan".
    return column.map(codes).fillna(encode(np.nan)).astype(np.int64)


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
    """Lines 39–113 over every row; skew and the category filter look at the first `first_part` rows."""

    def __init__(self, first_part: int = 0) -> None:
        self.first_part = first_part

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorFeatures":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        train_test = X.reset_index(drop=True).copy()
        numeric_feats = [x for x in train_test.columns[1:] if 'cont' in x]
        categorical_feats = [x for x in train_test.columns[1:] if 'cat' in x]
        cut = self.first_part or len(train_test)
        train, test = X.iloc[:cut], X.iloc[cut:]
        skewed = train[numeric_feats].apply(lambda x: skew(x.dropna()))
        for feats in skewed[skewed > 0.25].index:
            train_test[feats] = train_test[feats] + 1
            train_test[feats], _ = boxcox(train_test[feats])
        # Without a test part every training value would be "only in one part"; nothing to compare.
        if len(test):
            text = [c for c in train.columns if train[c].dtype == object or pd.api.types.is_string_dtype(train[c])]
            for column in text:
                if train[column].nunique() != test[column].nunique():
                    set_train, set_test = set(train[column].unique()), set(test[column].unique())
                    remove = (set_train - set_test).union(set_test - set_train)
                    train_test[column] = train_test[column].where(~train_test[column].isin(remove), np.nan)
        for col in SQRT_COLUMNS:
            train_test[col] = np.sqrt(preprocessing.minmax_scale(train_test[col]))
        for col in LOG_COLUMNS:
            train_test[col] = np.log(preprocessing.minmax_scale(train_test[col]) + 0000.1)
        train_test["cont14"] = (np.maximum(train_test["cont14"] - 0.179722, 0) / 0.665122) ** 0.25
        pairs = {}
        for first, second in itertools.combinations(COMB_FEATURE, 2):
            pairs[first + "_" + second] = _encoded(train_test[first] + train_test[second])
        train_test = pd.concat([train_test, pd.DataFrame(pairs)], axis=1)
        for col in categorical_feats:
            train_test[col] = _encoded(train_test[col])
        train_test[numeric_feats] = StandardScaler().fit_transform(train_test[numeric_feats].values)
        return train_test.drop(columns=['id'])


class FoldAverageFair(RegressorMixin, BaseEstimator):
    """Lines 121–179: ten fold models with the fair objective, predictions averaged."""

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
        pred = None
        for m in self.models_:
            y_pred = np.exp(m.predict(d_test, iteration_range=(0, m.best_iteration + 1))) - SHIFT
            pred = y_pred if pred is None else pred + y_pred
        return pred / self.n_folds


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
