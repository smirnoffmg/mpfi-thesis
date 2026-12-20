"""CES adapter: Kaggle kernel jerifate/customer-satisfaction-modeling-logistic-lgbm (E70, 05.11.2026).

santander-customer-satisfaction: whether a customer is unsatisfied. The notebook's
LightGBM model re-expressed as a scikit-learn Pipeline; the notebook is not executed.
Cell numbers are those of customer-satisfaction-modeling-logistic-lgbm.ipynb.

  prep     — var3 == -999999 replaced by 2 on the training rows only (cell 22: the author
             replaces it in train_df, never in test_df, so holdout rows keep -999999); ID
             dropped (cell 24).
  scale    — StandardScaler fitted on every training row, the test rows transformed by it
             (cell 26).
  model    — the training rows split 70/30 (cell 33, train_test_split, unstratified); SMOTE
             with defaults on the 70 % (cell 34); the 30 % split again 50/50 into a test and a
             validation half (cell 40); lgb.train on the SMOTE rows (gbdt, binary, metric auc,
             up to 5000 rounds, 20 leaves, depth -1, min_data_in_leaf 80, lr 0.001; cell 41)
             with early stopping after 300 rounds on the validation half (cell 42); the score
             is Booster.predict on the scaled test rows (cell 45), which in today's LightGBM
             uses the best iteration.

The three random steps (both splits and SMOTE) have no seed in the notebook; they take the
run's model seed (01.11 a). LightGBM runs on its library default seeds in the notebook;
here the library default seed is replaced by the run seed (no bagging, no feature
fraction, so it changes nothing).

Library drift (20.10/7): the author's `train_df['var3'].replace(..., inplace=True)` does
nothing under pandas 3 Copy-on-Write; the replacement is made, as the author's pandas did.

Not carried over, because their output never reaches the submission: the PCA of cell 27
(the author concludes "We cant use PCA", cell 31), the unused split of the unscaled table
(cell 32), the LogisticRegression on the SMOTE rows and its printed scores (cells 36–38),
EDA, tables and plots (cells 2–20, 28–30), the submission file (cells 44, 47).

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
ROC AUC, predictions are labels at the training part's class share (20.10/5).

Data: the competition's training frame as check-data built it (E65), cached as
<data_dir>/frame.parquet on first load.
"""

import os
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "jerifate/customer-satisfaction-modeling-logistic-lgbm"
COMPETITION = "santander-customer-satisfaction"
TASK = "binary"
TARGET = "TARGET"
METRIC = "roc_auc"
MSS_COLUMNS = ("var15", "saldo_medio_var5_hace2", "saldo_medio_var5_ult1")  # 20.10/4
# The LightGBM settings live inside the wrapper; mpfi moves them by name (PPS).
MODEL_PARAMS = ("num_leaves", "min_data_in_leaf")
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))

PARAMS = {
    "n_estimators": 5000,
    "max_depth": -1,
    "learning_rate": 0.001,
    "boosting": "gbdt",
    "objective": "binary",
    "metric": "auc",
}


class AuthorPrep(BaseEstimator, TransformerMixin):
    """Cells 22 and 24: the var3 fix reaches only the rows the pipeline is fitted on."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorPrep":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return X.drop(columns=["ID"])

    def fit_transform(self, X: pd.DataFrame, y: Any = None, **fit_params: Any) -> pd.DataFrame:
        out = self.transform(X)
        out["var3"] = out["var3"].replace(-999999, 2)
        return out


class SmoteEarlyStoppedLightGBM(ClassifierMixin, BaseEstimator):
    """Cells 33, 34, 40–42: SMOTE on 70 %, early stopping on half of the other 30 %."""

    def __init__(self, num_leaves: int = 20, min_data_in_leaf: int = 80,
                 stopping_rounds: int = 300, random_state: int = 0) -> None:
        self.num_leaves = num_leaves
        self.min_data_in_leaf = min_data_in_leaf
        self.stopping_rounds = stopping_rounds
        self.random_state = random_state

    def fit(self, X: np.ndarray, y: Any) -> "SmoteEarlyStoppedLightGBM":
        y = pd.Series(np.asarray(y))
        self.classes_ = np.unique(y)
        x_fit, x_rest, y_fit, y_rest = train_test_split(
            X, y, test_size=0.3, random_state=self.random_state
        )
        x_over, y_over = SMOTE(random_state=self.random_state).fit_resample(x_fit, y_fit)
        _, x_val, _, y_val = train_test_split(
            x_rest, y_rest, test_size=0.5, random_state=self.random_state
        )
        params = {**PARAMS, "num_leaves": self.num_leaves,
                  "min_data_in_leaf": self.min_data_in_leaf, "n_jobs": N_JOBS,
                  "seed": self.random_state}
        self.booster_ = lgb.train(
            params,
            lgb.Dataset(x_over, label=y_over),
            valid_sets=lgb.Dataset(x_val, label=y_val),
            valid_names=["train", "valid"],
            callbacks=[lgb.early_stopping(self.stopping_rounds, verbose=False)],
        )
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        positive = self.booster_.predict(X)
        return np.column_stack([1 - positive, positive])

    def predict(self, X: np.ndarray) -> np.ndarray:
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
        [
            ("prep", AuthorPrep()),
            ("scale", StandardScaler()),
            ("model", SmoteEarlyStoppedLightGBM()),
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
