"""CES adapter: Kaggle kernel yuansun/lb-0-84-for-starters (E70, 05.11.2026).

santander-customer-satisfaction: whether a customer is unsatisfied. The kernel's script
re-expressed as a scikit-learn Pipeline; the script itself is not executed. Line numbers
are those of original/lb-0-84-for-starters.py.

  constant — a column with zero standard deviation on the training rows is dropped
             (l. 29–36); the author's loop also looks at ID and TARGET, neither constant.
  dedup    — a column equal (`np.array_equal`) to an earlier one is dropped (l. 38–48),
             over the training rows; ID comes first, as in the author's table.
  id       — ID is dropped and the model sees a bare array, as the author's `.values`
             does (l. 50–54).
  model    — XGBClassifier, 350 trees, depth 5, learning rate 0.03, subsample 0.95,
             colsample_bytree 0.85, missing nan, seed 4242 in the author's run (l. 61),
             fitted on every training row with early stopping after 20 rounds on the AUC of
             a 30 % split of those same rows (`train_test_split(..., test_size=0.3)`,
             l. 63–66). The author's split is unseeded; here it takes the run's model seed
             (01.11 a). The score is the probability of the positive class (l. 71).

Not carried over: the listing of ../input (l. 20), the row counts len_train/len_test
(l. 57–58, unused), the training AUC printout (l. 68), the submission file (l. 73–74) and
the unused imports (matplotlib, RandomForestClassifier, Pipeline, OneClassSVM).

Behaviour on today's libraries (20.10/7): early_stopping_rounds and eval_metric are
set on the estimator (xgboost 2+ takes them no longer in fit); after early stopping
predict_proba uses best_iteration, as xgboost does today.

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
ROC AUC, predictions are labels at the training part's class share (20.10/5): the top
share of scores is positive.

Data: the competition's training frame as check-data built it (E65), cached as
<data_dir>/frame.parquet on first load (sha256 175a14b63e0942308d6802a6d10292c36e38fae8a084b96a212033fce975c625).
"""

import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin, clone
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "yuansun/lb-0-84-for-starters"
COMPETITION = "santander-customer-satisfaction"
TASK = "binary"
TARGET = "TARGET"
METRIC = "roc_auc"
MSS_COLUMNS = ("var15", "saldo_medio_var5_hace2", "saldo_medio_var5_ult1")  # 20.10/4
SPLIT_SEED = kaggle.SPLIT_SEED
AUTHOR_SEED = 4242

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))


class DropConstant(BaseEstimator, TransformerMixin):
    def fit(self, X: pd.DataFrame, y: Any = None) -> "DropConstant":
        self.kept_ = [c for c in X.columns if not X[c].std() == 0]
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return X[self.kept_]


class DropDuplicates(BaseEstimator, TransformerMixin):
    def fit(self, X: pd.DataFrame, y: Any = None) -> "DropDuplicates":
        columns = list(X.columns)
        dropped = set()
        for i in range(len(columns) - 1):
            v = X[columns[i]].to_numpy()
            for j in range(i + 1, len(columns)):
                if np.array_equal(v, X[columns[j]].to_numpy()):
                    dropped.add(columns[j])
        self.kept_ = [c for c in columns if c not in dropped]
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return X[self.kept_]


class DropIdToArray(BaseEstimator, TransformerMixin):
    def fit(self, X: pd.DataFrame, y: Any = None) -> "DropIdToArray":
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        return X.drop(columns=["ID"]).to_numpy()


class EvalSplitFit(ClassifierMixin, BaseEstimator):
    """L. 63–66: the booster is fitted on every row and stops early on 30 % of them."""

    def __init__(self, estimator: Any = None, test_size: float = 0.3, random_state: int = 0) -> None:
        self.estimator = estimator
        self.test_size = test_size
        self.random_state = random_state

    def fit(self, X: np.ndarray, y: Any) -> "EvalSplitFit":
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        _, X_eval, _, y_eval = train_test_split(
            X, y, test_size=self.test_size, random_state=self.random_state
        )
        self.model_ = clone(self.estimator).fit(X, y, eval_set=[(X_eval, y_eval)], verbose=False)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.model_.predict_proba(X)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.model_.predict(X)


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    booster = XGBClassifier(
        missing=np.nan,
        max_depth=5,
        n_estimators=350,
        learning_rate=0.03,
        subsample=0.95,
        colsample_bytree=0.85,
        early_stopping_rounds=20,
        eval_metric="auc",
        random_state=AUTHOR_SEED,
        n_jobs=N_JOBS,
    )
    return Pipeline(
        [
            ("constant", DropConstant()),
            ("dedup", DropDuplicates()),
            ("id", DropIdToArray()),
            ("model", EvalSplitFit(booster, random_state=AUTHOR_SEED)),
        ]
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
