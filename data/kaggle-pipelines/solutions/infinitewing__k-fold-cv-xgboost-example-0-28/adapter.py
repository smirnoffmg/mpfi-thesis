"""CES adapter: Kaggle kernel infinitewing/k-fold-cv-xgboost-example-0-28 (E70, 03.11.2026).

porto-seguro-safe-driver-prediction: whether a driver files a claim within a year. The
notebook's mean of five XGBoost folds re-expressed as a scikit-learn Pipeline; the
notebook is not executed. Cell numbers are those of the .ipynb.

  read   — cell 6: the features are every column but target and id, in the file's
           order, as one numeric matrix (`np.array(df.drop([...]))`); "-1" stays a value,
           as the author reads the csv without `na_values`.
  model  — cells 8, 10: KFold(5, shuffle, random_state 3228) over the rows it is trained
           on; on each fold an XGBoost booster (binary:logistic, eta 0.02, max_depth 4,
           subsample 0.9, colsample_bytree 0.9, eval_metric auc, seed 99) trained for up
           to 5000 rounds, stopping after 100 rounds without a better normalized Gini
           (cell 4, `gini_xgb`, maximize) on the fold held out, the last entry of the
           watchlist. It predicts with the full booster (`model.predict(d_test)` without
           a tree limit: best round plus the 100 rounds after it). Cell 12: the score is
           the per-row sum of the five predictions in fold order, divided by 5.

Seeds: the author's xgboost seed 99 is `seed` = random_state, so the author's run is
random_state 99. The fold shuffle keeps the author's fixed random_state 3228.

Behaviour on today's libraries (20.10/7), the same as the E71 check gives the original:
`np.float` → float; xgboost takes the watchlist as `evals=` and the Gini as
`custom_metric`; `silent` is no longer a parameter (it only set logging) and is not
passed. Cell 12 sums numpy float32 scalars starting from the integer 0; under numpy 2
(NEP 50) that sum stays float32, so the score is summed and divided in float32 here too.

The training part's own Gini in the watchlist (`(d_train, 'train')`) is printed every 50
rounds and never read: early stopping looks at the last entry, the held-out fold. It is
not evaluated here, which changes no tree.

Not carried over: printing of the evaluation log, the submission file (cell 12).

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
ROC AUC (the competition's normalized Gini is 2·AUC − 1), predictions are labels at the
training part's class share (20.10/5).

Data: the competition's training frame as check-data built it (E65), "-1" kept as in
the file, cached as <data_dir>/frame.parquet on first load.
"""

import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "infinitewing/k-fold-cv-xgboost-example-0-28"
COMPETITION = "porto-seguro-safe-driver-prediction"
TASK = "binary"
TARGET = "target"
METRIC = "roc_auc"
MSS_COLUMNS = ("ps_car_11_cat", "ps_calc_02", "ps_car_12")  # 20.10/4
# The booster's settings live inside the fold wrapper; mpfi moves them by name (PPS).
MODEL_PARAMS = ("max_depth", "subsample")
SPLIT_SEED = kaggle.SPLIT_SEED
KEY = "id"
AUTHOR_SEED = 99

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))

PARAMS = {'eta': 0.02, 'colsample_bytree': 0.9, 'objective': 'binary:logistic',
          'eval_metric': 'auc'}


def gini(actual: Any, pred: Any) -> float:
    rows = np.asarray(np.c_[actual, pred, np.arange(len(actual))], dtype=float)
    rows = rows[np.lexsort((rows[:, 2], -1 * rows[:, 1]))]
    gini_sum = rows[:, 0].cumsum().sum() / rows[:, 0].sum()
    gini_sum -= (len(actual) + 1) / 2.
    return float(gini_sum / len(actual))


def gini_xgb(preds: np.ndarray, dtrain: xgb.DMatrix) -> list[tuple[str, float]]:
    labels = dtrain.get_label()
    return [('gini', gini(labels, preds) / gini(labels, labels))]


class AuthorRead(BaseEstimator, TransformerMixin):
    """Cell 6: every column but id, as a numeric matrix."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorRead":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return X.drop(columns=[KEY], errors="ignore")


class XgbFolds(ClassifierMixin, BaseEstimator):
    """Cells 8–12: one XGBoost booster per shuffled KFold fold, each stopping on its held-out fold."""

    def __init__(self, n_splits: int = 5, fold_seed: int = 3228, max_depth: int = 4,
                 subsample: float = 0.9, random_state: int = AUTHOR_SEED) -> None:
        self.n_splits = n_splits
        self.fold_seed = fold_seed
        self.max_depth = max_depth
        self.subsample = subsample
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y: Any) -> "XgbFolds":
        train = np.array(X)
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        params = {**PARAMS, 'max_depth': self.max_depth, 'subsample': self.subsample,
                  'seed': self.random_state, 'nthread': N_JOBS}
        kf = KFold(n_splits=self.n_splits, random_state=self.fold_seed, shuffle=True)
        self.models_ = []
        for train_index, test_index in kf.split(train):
            d_train = xgb.DMatrix(train[train_index], y[train_index])
            d_valid = xgb.DMatrix(train[test_index], y[test_index])
            model = xgb.train(params, d_train, 5000, evals=[(d_valid, 'valid')],
                              custom_metric=gini_xgb, maximize=True, verbose_eval=False,
                              early_stopping_rounds=100)
            self.models_.append(model)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        d_test = xgb.DMatrix(np.array(X))
        score = np.float32(0) + self.models_[0].predict(d_test)
        for model in self.models_[1:]:
            score = score + model.predict(d_test)
        score = (score / self.n_splits).astype(np.float64)
        return np.column_stack([1 - score, score])

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.classes_[(self.predict_proba(X)[:, 1] >= 0.5).astype(int)]


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    return Pipeline([("read", AuthorRead()), ("model", XgbFolds())])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    features = frame.drop(columns=[TARGET])
    pipeline.fit(features.loc[~test], frame.loc[~test, TARGET])
    probabilities = pipeline.predict_proba(features.loc[test])[:, 1]
    metric = roc_auc_score(frame.loc[test, TARGET], probabilities)
    labels = kaggle.labels_at_share(probabilities, float(frame.loc[~test, TARGET].mean()))
    return RunResult(float(metric), frame.index[test].to_numpy(), labels)
