"""CES adapter: Kaggle kernel manels/xgb-10-features (E70 rules, transfer of 03.11.2026).

santander-customer-satisfaction: whether a customer is unsatisfied. The kernel's script
re-expressed as a scikit-learn Pipeline; the script itself is not executed. Line numbers
are those of xgb-10-features.py.

  std      — `std`, the population standard deviation (ddof 0, as `np.std` gives) of a
             row over every original feature, ID and TARGET dropped (l. 16–17, 23). The
             author computes it on train and test concatenated (l. 21), but row by row,
             so nothing passes between rows.
  select   — the author's ten columns, in his order: var15, saldo_var30, std,
             num_var22_ult3, imp_op_var39_ult1, num_var45_hace3, saldo_medio_var5_hace2,
             var3, saldo_medio_var8_ult3, ind_var41_0 (l. 26–38), as a float64 matrix
             (`np.array(train)`, l. 52).
  model    — the mean of three boosters of `xgb.train` (binary:logistic, eta 0.025,
             max_depth 5, subsample 0.8, colsample_bytree 0.6, eval_metric auc, 325
             rounds) with seeds 1, 2, 3 (l. 42–50, 56–74). The run's model seed s shifts
             them to s+1, s+2, s+3, so seed 0 is the author's run.

Kept as written: the list of ten columns is typed in by the author, who says he chose
it by forward selection with 4-fold CV (l. 1, 25–35) outside the script; it is used as
given. The watchlist only prints the training AUC every 25 rounds (l. 67–68); `silent`
is no longer an xgboost parameter and is left out.

Not carried over: the printouts and the submission file (l. 75); the unused `features`
(l. 22).

Library drift (20.10/7): xgboost 3 grows trees with `hist` by default where the author's
2016 xgboost used `exact`; the default is kept on both sides of the E71 check. The test
DMatrix is built from the column-named frame (l. 63) while the training one comes from a
nameless array (l. 62); here both are nameless arrays, the same values in the same order.

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
ROC AUC, predictions are labels at the training part's class share (20.10/5).

Data: the competition's training frame as check-data built it (E65), cached as
<data_dir>/frame.parquet on first load.
"""

import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "manels/xgb-10-features"
COMPETITION = "santander-customer-satisfaction"
TASK = "binary"
TARGET = "TARGET"
METRIC = "roc_auc"
MSS_COLUMNS = ("var15", "saldo_medio_var5_hace2", "saldo_medio_var5_ult1")  # 20.10/4
# The booster settings live inside the wrapper; mpfi moves them by name (PPS).
MODEL_PARAMS = ("max_depth", "num_rounds")
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))

SELECTED = [
    "var15", "saldo_var30", "std", "num_var22_ult3", "imp_op_var39_ult1",
    "num_var45_hace3", "saldo_medio_var5_hace2", "var3", "saldo_medio_var8_ult3",
    "ind_var41_0",
]


class RowStd(BaseEstimator, TransformerMixin):
    def fit(self, X: pd.DataFrame, y: Any = None) -> "RowStd":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        features = X.drop(columns=["ID"], errors="ignore")
        out = features.copy()
        out["std"] = np.std(features.to_numpy(dtype=float), axis=1)
        return out


class Columns(BaseEstimator, TransformerMixin):
    def __init__(self, columns: list[str] | None = None) -> None:
        self.columns = columns

    def fit(self, X: pd.DataFrame, y: Any = None) -> "Columns":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return X[list(self.columns or SELECTED)]


class SeedAveragedXGB(ClassifierMixin, BaseEstimator):
    """L. 42–74: the mean probability of `n_seed` boosters with seeds random_state+1.."""

    def __init__(self, n_seed: int = 3, num_rounds: int = 325, eta: float = 0.025,
                 max_depth: int = 5, subsample: float = 0.8, colsample_bytree: float = 0.6,
                 random_state: int = 0) -> None:
        self.n_seed = n_seed
        self.num_rounds = num_rounds
        self.eta = eta
        self.max_depth = max_depth
        self.subsample = subsample
        self.colsample_bytree = colsample_bytree
        self.random_state = random_state

    def _params(self, i: int) -> dict[str, Any]:
        return {"objective": "binary:logistic", "eta": self.eta, "eval_metric": "auc",
                "max_depth": self.max_depth, "subsample": self.subsample,
                "colsample_bytree": self.colsample_bytree, "nthread": N_JOBS,
                "seed": self.random_state + 1 + i}

    def fit(self, X: pd.DataFrame, y: Any) -> "SeedAveragedXGB":
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        train = xgb.DMatrix(np.array(X), label=y)
        self.boosters_ = [xgb.train(self._params(i), train, self.num_rounds)
                          for i in range(self.n_seed)]
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        test = xgb.DMatrix(np.array(X))
        positive = np.zeros(len(X))
        for booster in self.boosters_:
            positive += booster.predict(test)
        positive = positive / self.n_seed
        return np.column_stack([1 - positive, positive])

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
    return Pipeline(
        [("std", RowStd()), ("select", Columns()), ("model", SeedAveragedXGB())]
    )


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    features = frame.drop(columns=[TARGET])
    pipeline.fit(features.loc[~test], frame.loc[~test, TARGET])
    probabilities = pipeline.predict_proba(features.loc[test])[:, 1]
    metric = roc_auc_score(frame.loc[test, TARGET], probabilities)
    share = float(frame.loc[~test, TARGET].mean())
    labels = kaggle.labels_at_share(probabilities, share)
    return RunResult(float(metric), frame.index[test].to_numpy(), labels)
