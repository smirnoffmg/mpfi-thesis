"""CES adapter: Kaggle kernel rocklen/santander-customer-satisfaction (E70, 04.11.2026).

santander-customer-satisfaction: whether a customer is unsatisfied. The notebook's one
submission (cells 39–45) re-expressed as an imblearn Pipeline; the notebook is not
executed. Cell numbers are those of santander-customer-satisfaction.ipynb.

  constant — every column with one distinct value in the training rows is dropped
             (cell 17, `nunique() == 1`), from the holdout as well.
  (ID)     — dropped from the features (cell 26); the frame keeps it, the steps drop it.
  under    — RandomUnderSampler with defaults: every majority row the minority does not
             match is removed at random (cell 29). The author leaves it unseeded; it takes
             the run's model seed (01.11 a).
  scale    — StandardScaler fitted on all undersampled rows (cell 31), before the split
             of the next step; the holdout is scaled with it (cell 41).
  model    — train_test_split of the undersampled, scaled rows, test_size 0.25,
             random_state 42 (cell 39, the author's fixed seed), and a CatBoostClassifier
             with defaults fitted on its 75 % (cell 40); the quarter held out is unused.
             The author submits `predict` labels at 0.5 (cells 42, 44); here the
             probability of the positive class is kept for the metric.

The author trains CatBoost with task_type="GPU"; this adapter runs on CPU with the CPU
defaults (border_count 254 instead of the GPU's 128, MVS bootstrap with subsample 0.8
instead of Bayesian, per the CatBoost documentation) — a backend change, see check.json
e70.review. CatBoost's seed (random_seed, default 0) is the run's model seed; depth 6 is
CatBoost's default, named so that PPS can move it. l2_leaf_reg is left unset: setting it,
even to its default 3, turns off the automatic learning rate (0.0178 here instead of 0.03).

Not carried over: the input listing (cells 0, 4), head/describe/info/shape printouts
(cells 7–14, 18), the duplicate check (cell 15), boxplots (cell 19), the outlier count
(cells 20–21; their removal in cell 22 is commented out), class-count plots (cells 24,
30), the min-max scaled copy (cell 31, used only in the comparison), and the comparison
of six models on three scalings (cells 34–36), from which the author picked CatBoost on
standard-scaled data (cell 37); it does not feed the submission.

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
from catboost import CatBoostClassifier
from imblearn.pipeline import Pipeline
from imblearn.under_sampling import RandomUnderSampler
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "rocklen/santander-customer-satisfaction"
COMPETITION = "santander-customer-satisfaction"
TASK = "binary"
TARGET = "TARGET"
METRIC = "roc_auc"
MSS_COLUMNS = ("var15", "saldo_medio_var5_hace2", "saldo_medio_var5_ult1")  # 20.10/4
MODEL_PARAMS = ("depth",)
SPLIT_SEED = kaggle.SPLIT_SEED
KEY = "ID"

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))


class DropConstant(BaseEstimator, TransformerMixin):
    def fit(self, X: pd.DataFrame, y: Any = None) -> "DropConstant":
        self.kept_ = [c for c in X.columns if X[c].nunique() != 1 and c != KEY]
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return X[self.kept_]


class SplitCatBoost(ClassifierMixin, BaseEstimator):
    """The author's cells 39–40: CatBoost fitted on 75 % of the rows it is given."""

    def __init__(self, test_size: float = 0.25, split_seed: int = 42, random_state: int = 0,
                 depth: int = 6) -> None:
        self.test_size = test_size
        self.split_seed = split_seed
        self.random_state = random_state
        self.depth = depth

    def fit(self, X: Any, y: Any) -> "SplitCatBoost":
        X_fit, _, y_fit, _ = train_test_split(
            X, y, test_size=self.test_size, random_state=self.split_seed
        )
        self.model_ = CatBoostClassifier(
            random_seed=self.random_state, depth=self.depth,
            thread_count=N_JOBS, verbose=False, allow_writing_files=False,
        )
        self.model_.fit(X_fit, y_fit)
        self.classes_ = self.model_.classes_
        return self

    def predict_proba(self, X: Any) -> np.ndarray:
        return self.model_.predict_proba(X)

    def predict(self, X: Any) -> np.ndarray:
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
    return Pipeline(
        [
            ("constant", DropConstant()),
            ("under", RandomUnderSampler(random_state=0)),
            ("scale", StandardScaler().set_output(transform="pandas")),
            ("model", SplitCatBoost()),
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
    labels = kaggle.labels_at_share(probabilities, float(frame.loc[~test, TARGET].mean()))
    return RunResult(float(metric), frame.index[test].to_numpy(), labels)
