"""CES adapter: Kaggle kernel happycube/ordinal-xgb-ii-lb-45787-cv-es (E70, 05.11.2026).

bnp-paribas-cardif-claims-management: whether a claim can be accelerated. The kernel's
script re-expressed as a scikit-learn Pipeline; the script itself is not executed. Line
numbers are those of original/ordinal-xgb-ii-lb-45787-cv-es.py.

  prepare — only the 56 columns of `tokeep` (l. 16–29). For each text column (l. 32–58):
            training values absent from the holdout and holdout values absent from the
            training part become 'Orphans' (l. 35–36), gaps 'Missing' (l. 37–38); the
            column is replaced by the training mean and standard deviation of the target
            per value, kept only for values seen at least 50 times in the training part
            (l. 41–56). Remaining gaps −1, all as float (l. 61–64); numeric columns first in
            frame order, then `<col>_avg`, `<col>_std` per text column, as the merges leave
            them (l. 50–57, 69–70).
  model   — ten xgboost boosters (binary:logistic, eta 0.01, min_child_weight 1,
            subsample 0.94, colsample_bytree 0.45, depth 11, logloss), one per fold of an
            unshuffled 10-fold StratifiedKFold of the training part, each trained for
            num_rounds = 1 round (l. 88: the author's "Change num_rounds to 1500" is not
            done in the code) with early stopping after 100 on its validation fold, on a
            CSR matrix (zeros are missing values to xgboost, l. 103, 113–118); the
            submission is the geometric mean of the ten boosters' test predictions at
            their best iteration (l. 124, 134–145).

Not carried over: the out-of-fold predictions and their printed log loss and the training
file simplexgbtrain.csv (l. 124–129, 146–151) — they do not reach the test predictions;
the unused StandardScaler (l. 81). The author sets no xgboost seed (0 by default); here
the run's model seed. Behaviour on today's libraries (20.10/7), the same as the E71 check
gives the original: model_selection.StratifiedKFold without random_state (it has no effect
unshuffled and today raises); the best iteration as iteration_range instead of the removed
ntree_limit; text columns as object, gaps filled by assignment, value counts named as
pandas 1 named them (original-env/patches.md); the booster starts from today's intercept
estimated from the training target, so one round at eta 0.01 gives near-constant scores.

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
ROC AUC, predictions are labels at the training part's class share (20.10/5).

Data: the competition's training frame as check-data built it (E65), cached as
<data_dir>/frame.parquet on first load (the same frame as khaledfayed/xgb-quick-hack1).
"""

import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.sparse import csr_matrix
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "happycube/ordinal-xgb-ii-lb-45787-cv-es"
COMPETITION = "bnp-paribas-cardif-claims-management"
TASK = "binary"
TARGET = "target"
METRIC = "roc_auc"
MSS_COLUMNS = ("v22", "v50", "v56")  # 20.10/4
# The XGBoost settings live inside the wrapper; mpfi moves them by name (PPS).
MODEL_PARAMS = ("max_depth", "min_child_weight")
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))
TOKEEP = ['v4', 'v6', 'v9', 'v10', 'v12', 'v14', 'v16',
          'v18', 'v19', 'v21', 'v34', 'v36', 'v38', 'v39',
          'v40', 'v45', 'v50', 'v53', 'v57', 'v58',
          'v62', 'v68', 'v69', 'v72', 'v80', 'v81',
          'v82', 'v85', 'v88', 'v90',
          'v93', 'v98', 'v99', 'v100', 'v114', 'v115',
          'v119', 'v120', 'v123', 'v124', 'v127', 'v129', 'v22',
          'v24', 'v30', 'v31', 'v47', 'v52', 'v56', 'v66',
          'v71', 'v75', 'v79', 'v112', 'v113', 'v125']
SPLITS = 10
NUM_ROUNDS = 1
MIN_COUNT = 50


def _is_text(column: pd.Series) -> bool:
    return not pd.api.types.is_numeric_dtype(column)


class AuthorPrepare(BaseEstimator, TransformerMixin):
    """Lines 11–76 over the training part (first `first_part` rows) and the holdout together."""

    def __init__(self, first_part: int = 0) -> None:
        self.first_part = first_part

    def _parts(self, X: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
        kept = [c for c in X.columns if c in TOKEEP]
        X = X[kept].astype({c: object for c in kept if _is_text(X[c])})
        cut = self.first_part or len(X)
        return X.iloc[:cut].copy(), X.iloc[cut:].copy()

    @staticmethod
    def _orphaned(train: pd.DataFrame, test: pd.DataFrame, col: str) -> tuple[pd.Series, pd.Series]:
        a, b = train[col].copy(), test[col].copy()
        a.loc[~train[col].isin(test[col])] = 'Orphans'
        b.loc[~test[col].isin(a)] = 'Orphans'
        return a.fillna('Missing'), b.fillna('Missing')

    def fit(self, X: pd.DataFrame, y: Any) -> "AuthorPrepare":
        train, test = self._parts(X)
        target = pd.Series(np.asarray(y)[: len(train)], index=train.index, name='target')
        self.text_ = [c for c in train.columns if _is_text(train[c])]
        self.numeric_ = [c for c in train.columns if c not in self.text_]
        self.stats_ = {}
        for col in self.text_:
            values, _ = self._orphaned(train, test, col)
            counts = values.value_counts()
            frequent = counts.index[counts >= MIN_COUNT]
            grouped = target.groupby(values)
            self.stats_[col] = (grouped.mean().loc[frequent], grouped.std().loc[frequent])
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        train, test = self._parts(X)
        out = pd.concat([train[self.numeric_], test[self.numeric_]])
        for col in self.text_:
            values = pd.concat(self._orphaned(train, test, col))
            avg, std = self.stats_[col]
            out[col + '_avg'] = values.map(avg)
            out[col + '_std'] = values.map(std)
        return out.fillna(-1).astype(float)


class FoldGeoMeanXGB(ClassifierMixin, BaseEstimator):
    """Lines 87–145: one booster per unshuffled stratified fold, geometric mean on test."""

    def __init__(self, random_state: int = 0, max_depth: int = 11,
                 min_child_weight: float = 1.0) -> None:
        self.random_state = random_state
        self.max_depth = max_depth
        self.min_child_weight = min_child_weight

    def fit(self, X: Any, y: Any) -> "FoldGeoMeanXGB":
        X, y = np.asarray(X, dtype=float), np.asarray(y)
        self.classes_ = np.unique(y)
        params = {"objective": "binary:logistic", "eta": 0.01, "min_child_weight": self.min_child_weight,
                  "subsample": 0.94, "colsample_bytree": 0.45, "silent": 1, "max_depth": self.max_depth,
                  "eval_metric": "logloss", "seed": self.random_state, "nthread": N_JOBS}
        self.boosters_ = []
        for fit_rows, valid_rows in StratifiedKFold(n_splits=SPLITS, shuffle=False).split(X, y):
            dfit = xgb.DMatrix(csr_matrix(X[fit_rows]), y[fit_rows])
            dvalid = xgb.DMatrix(csr_matrix(X[valid_rows]), y[valid_rows])
            booster = xgb.train(params, dfit, NUM_ROUNDS, evals=[(dfit, 'train'), (dvalid, 'eval')],
                                early_stopping_rounds=100, verbose_eval=False)
            self.boosters_.append(booster)
        return self

    def predict_proba(self, X: Any) -> np.ndarray:
        dtest = xgb.DMatrix(csr_matrix(np.asarray(X, dtype=float)))
        product = None
        for booster in self.boosters_:
            p = booster.predict(dtest, iteration_range=(0, booster.best_iteration + 1))
            product = p if product is None else product * p
        positive = np.power(product, 1. / SPLITS)
        return np.column_stack([1 - positive, positive])


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    return Pipeline([("prepare", AuthorPrepare()), ("model", FoldGeoMeanXGB())])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    train, held = frame.loc[~test], frame.loc[test]
    if "prepare" in pipeline.named_steps:
        pipeline.set_params(prepare__first_part=len(train))
    prepare, model = pipeline[:-1], pipeline.steps[-1][1]
    y = train[TARGET].to_numpy()
    # Like the author's PrepareData(train, test), the preparation sees both parts at once.
    features = prepare.fit(pd.concat([train, held]).drop(columns=[TARGET]), y).transform(
        pd.concat([train, held]).drop(columns=[TARGET]))
    model.fit(features.iloc[:len(train)], y)
    probabilities = model.predict_proba(features.iloc[len(train):])[:, 1]
    metric = roc_auc_score(held[TARGET], probabilities)
    labels = kaggle.labels_at_share(probabilities, float(train[TARGET].mean()))
    return RunResult(float(metric), frame.index[test].to_numpy(), labels)
