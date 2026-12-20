"""CES adapter: Kaggle kernel modkzs/lexical-encoding-feature-comb (E70, 01.11.2026).

allstate-claims-severity: the loss of an insurance claim. The kernel's script
re-expressed as a scikit-learn Pipeline; the script itself is not executed. Line
numbers are those of lexical-encoding-feature-comb.py.

  features — over the training and test rows together (l. 56–79): numeric columns whose
             skew on the training rows exceeds 0.25 shifted by one and Box-Cox
             transformed with one lambda for all rows (l. 38–52); the 595 pairs of 35
             listed categorical columns concatenated and coded as a base-26 number of
             their letters (l. 15–20, 63–67); the 116 categorical columns of train.csv
             coded the same way (l. 70–72; the pairs are coded once, since the list is
             taken from train.csv, not from the joined table); numeric columns
             standardised (l. 74–76). Fitted on every row at once, training part first
             (`first_part` rows). The coding is computed once per distinct value instead
             of per row; the numbers are the same.
  model    — one xgboost (fair loss with c 2 as the objective, lr 0.03, depth 12,
             min_child_weight 100, subsample and colsample_bytree 0.7, seed 0) trained on
             log(loss + 200) for up to 20000 rounds, stopping when the MAE on its own
             training rows has not improved for 25 rounds, predicting exp(·) − 200 at its
             best iteration (l. 23–35, 73, 83–93, 115, 145–158, 173). kfolds is 1
             (l. 117), so the fold branch (l. 118–144) never runs.

Kept as written (a train/test skew of the author's, not leakage under 12.10/5: no holdout
label reaches training). Training takes `train.columns[1:-1]` of a table whose columns
are id, cat1–cat116, cont1–cont14, loss and then the pairs (l. 147–149), so the model is
fitted on the 130 columns, log(loss + 200) and the first 594 pairs; prediction takes
`test.columns[1:]` after dropping loss (l. 79, 146): the 130 columns and all 595 pairs.
Both are 725 columns passed as bare arrays, so from column 131 on the test columns are
shifted by one against the training ones. `FairBoost` builds the training matrix the
same way: log(y + 200) inserted after the 130 columns, the last pair dropped.

Not carried over: the prints of skew and losses, the commented-out xgb.cv (l. 95–113),
the fold branch (never runs), the submission file (l. 164–175).

Today's xgboost and scikit-learn (20.10/7): custom_metric for the author's feval,
iteration_range for best_ntree_limit; 'reg:linear' and 'silent' are passed as written
(the custom objective replaces the first, the second is ignored) — as in the E71 check.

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
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "modkzs/lexical-encoding-feature-comb"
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
COMB_FEATURE = ('cat80,cat87,cat57,cat12,cat79,cat10,cat7,cat89,cat2,cat72,cat81,cat11,cat1,'
                'cat13,cat9,cat3,cat16,cat90,cat23,cat36,cat73,cat103,cat40,cat28,cat111,cat6,'
                'cat76,cat50,cat5,cat4,cat14,cat38,cat24,cat82,cat25').split(',')


def encode(charcode: str) -> int:
    r = 0
    ln = len(charcode)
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
    """Lines 38–79 over every row; skew is judged on the first `first_part` rows."""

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
        pairs = {first + "_" + second: _encoded(train_test[first] + train_test[second])
                 for first, second in itertools.combinations(COMB_FEATURE, 2)}
        for col in cats:
            train_test[col] = _encoded(train_test[col])
        train_test[numeric_feats] = StandardScaler().fit_transform(train_test[numeric_feats].values)
        train_test = pd.concat([train_test, pd.DataFrame(pairs)], axis=1)
        return train_test.drop(columns=['id'])


class FairBoost(RegressorMixin, BaseEstimator):
    """Lines 83–93 and 145–158: one booster with the fair objective, stopped on its training rows."""

    def __init__(self, random_state: int = 0, max_depth: int = 12, min_child_weight: int = 100,
                 n_rounds: int = 20000) -> None:
        self.random_state = random_state
        self.max_depth = max_depth
        self.min_child_weight = min_child_weight
        self.n_rounds = n_rounds

    def fit(self, X: pd.DataFrame, y: Any) -> "FairBoost":
        log_loss = np.log(np.asarray(y, dtype=float) + SHIFT)
        n_plain = sum(1 for c in X.columns if '_' not in c)
        values = X.to_numpy(dtype=float)
        # train.columns[1:-1]: the 130 plain columns, the target, all pairs but the last.
        train_values = np.hstack([values[:, :n_plain], log_loss[:, None], values[:, n_plain:-1]])
        params = {'seed': self.random_state, 'colsample_bytree': 0.7, 'silent': 1, 'subsample': 0.7,
                  'learning_rate': 0.03, 'objective': 'reg:linear', 'max_depth': self.max_depth,
                  'min_child_weight': self.min_child_weight, 'booster': 'gbtree', 'nthread': N_JOBS}
        dtrain = xgb.DMatrix(train_values, label=log_loss)
        self.booster_ = xgb.train(params, dtrain, self.n_rounds, [(dtrain, 'train'), (dtrain, 'eval')],
                                  obj=logregobj, custom_metric=xg_eval_mae, maximize=False,
                                  verbose_eval=False, early_stopping_rounds=25)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        dtest = xgb.DMatrix(X.to_numpy(dtype=float))
        best = self.booster_.best_iteration
        return np.exp(self.booster_.predict(dtest, iteration_range=(0, best + 1))) - SHIFT


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    return Pipeline([("features", AuthorFeatures()), ("model", FairBoost())])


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
