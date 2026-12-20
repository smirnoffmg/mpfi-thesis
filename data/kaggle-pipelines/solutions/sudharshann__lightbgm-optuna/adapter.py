"""CES adapter: Kaggle kernel sudharshann/lightbgm-optuna (E70).

higgs-boson: whether an event is a Higgs boson decay (signal, Label "s") or background.
The notebook's model re-expressed as a scikit-learn Pipeline; the notebook is not
executed. Cell numbers are those of lightbgm-optuna.ipynb.

  columns  — EventId dropped (cell 6); Weight is not in the frame (a train-only column,
             12.10/12), the author drops it in the same cell. The other 30 columns go to
             the model as they are, -999 included.
  model    — LGBMClassifier, objective binary, max_depth 9, subsample 0.773 (no
             subsample_freq, so no bagging, as in the author's LightGBM), colsample_bytree
             0.639, learning_rate 0.0124, reg_lambda 46.3, reg_alpha 16.96,
             min_child_samples 7, num_leaves 115, max_bin 523, cat_smooth 49, cat_l2 30.18
             (cell 10), up to 10 000 trees, stopping after 300 rounds without a better
             binary log loss on a tenth of the rows it is given (train_test_split
             test_size 0.1, random_state 0; cells 11–12). Label coded 0/1 as the author's
             LabelEncoder does (cell 3: b < s).

The parameters of cell 10 are written out by the author; the Optuna study of cells 7–9
(20 trials, its own 80/20 split) only prints its best values and nothing downstream reads
them, so it is not carried over. The author's LGBMClassifier has no random_state; here it
takes the run's model seed, and the E71 original gets the same seed in the same
constructor (original-env/patches.md). The early-stopping split keeps the author's seed 0.
Early stopping uses the callback API of LightGBM 4 (`early_stopping_rounds` and
`verbose` in `fit` were removed, 20.10/7).

Not carried over: listing the input files and printing the data (cells 0–2, 5), the
Optuna study (cells 7–9), the test file and the submission (cells 13–19: labels at 0.5,
inverse-encoded, ranked by argsort). The author submits `predict` labels; here the
probabilities are kept for the metric.

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
ROC AUC (the competition's AMS needs Weight, which is not a feature; the author prints
only log loss inside the study), predictions are labels at the training part's class
share (20.10/5).

Data: the competition's training frame as check-data built it (E65), Label coded 1/0,
cached as <data_dir>/frame.parquet on first load.
"""

import os
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.compose import ColumnTransformer
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "sudharshann/lightbgm-optuna"
COMPETITION = "higgs-boson"
TASK = "binary"
TARGET = "Label"
METRIC = "roc_auc"
MSS_COLUMNS = ("DER_mass_MMC", "DER_mass_transverse_met_lep", "DER_mass_vis")  # 20.10/4
# The LightGBM settings live inside the wrapper; mpfi moves them by name (PPS).
MODEL_PARAMS = ("max_depth", "min_child_samples")
SPLIT_SEED = kaggle.SPLIT_SEED
AUTHOR_VALID_SEED = 0

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))

LGBM_PARAMS = {
    'subsample': 0.7730780498269871,
    'colsample_bytree': 0.6387676696977731,
    'learning_rate': 0.0123564377640701,
    'reg_lambda': 46.29907650439835,
    'reg_alpha': 16.959124157211022,
    'num_leaves': 115,
    'max_bin': 523,
    'cat_smooth': 49,
    'cat_l2': 30.182489403995866,
}


class EarlyStoppedLGBM(ClassifierMixin, BaseEstimator):
    """Cells 10–12: a tenth of the rows held out for early stopping, then the booster."""

    def __init__(self, random_state: int = 0, max_depth: int = 9, min_child_samples: int = 7,
                 n_estimators: int = 10000, stopping_rounds: int = 300,
                 valid_seed: int = AUTHOR_VALID_SEED) -> None:
        self.random_state = random_state
        self.max_depth = max_depth
        self.min_child_samples = min_child_samples
        self.n_estimators = n_estimators
        self.stopping_rounds = stopping_rounds
        self.valid_seed = valid_seed

    def fit(self, X: pd.DataFrame, y: Any) -> "EarlyStoppedLGBM":
        X_fit, X_val, y_fit, y_val = train_test_split(X, y, test_size=0.1, random_state=self.valid_seed)
        self.model_ = lgb.LGBMClassifier(objective="binary", **LGBM_PARAMS, max_depth=self.max_depth,
                                         min_child_samples=self.min_child_samples,
                                         n_estimators=self.n_estimators, random_state=self.random_state,
                                         n_jobs=N_JOBS, verbose=-1)
        self.model_.fit(X_fit, y_fit, eval_set=[(X_val, y_val)], eval_metric=['binary_logloss'],
                        callbacks=[lgb.early_stopping(self.stopping_rounds, verbose=False)])
        self.classes_ = self.model_.classes_
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return self.model_.predict_proba(X)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.model_.predict(X)


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    frame[TARGET] = (frame[TARGET] == "s").astype(int)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    columns = ColumnTransformer([("drop", "drop", ["EventId"])], remainder="passthrough",
                                verbose_feature_names_out=False)
    return Pipeline([("columns", columns.set_output(transform="pandas")), ("model", EarlyStoppedLGBM())])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    features = frame.drop(columns=[TARGET])
    pipeline.fit(features.loc[~test], frame.loc[~test, TARGET])
    probabilities = pipeline.predict_proba(features.loc[test])[:, 1]
    metric = roc_auc_score(frame.loc[test, TARGET], probabilities)
    labels = kaggle.labels_at_share(probabilities, float(frame.loc[~test, TARGET].mean()))
    return RunResult(float(metric), frame.index[test].to_numpy(), np.asarray(labels))
