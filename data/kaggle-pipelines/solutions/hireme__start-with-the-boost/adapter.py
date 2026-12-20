"""CES adapter: Kaggle kernel hireme/start-with-the-boost (E70, 03.11.2026).

porto-seguro-safe-driver-prediction: whether a driver files a claim within a year. The
script's CatBoost ensemble re-expressed as a scikit-learn Pipeline; the script is not
executed. Line numbers are those of start-with-the-boost.py.

  prepare — -1 read as missing and filled with 999 (lines 20–25); the ps_calc_ columns
            dropped (29–31); float64 columns cast to float32 and integer columns other
            than id to int8 (33–38), the dtypes taken from the training part as the
            author takes them from train and applies them to test as well; the 32
            columns of the author's list kept in its order (43–79).
  model   — the mean probability of six CatBoostClassifier (Logloss, Newton leaf
            estimation with i+1 iterations, learning rate 0.057, l2_leaf_reg 23, depth 6,
            877 iterations, od_pval 1e-7, random_seed 200+i; lines 86–92), each fitted on
            the whole training part. No eval set is given, so od_pval never stops a fit.

The author's `gradient_iterations` is CatBoost's `leaf_estimation_iterations`: renamed in
CatBoost 0.5 (RELEASE.md, «Training parameter `gradient_iterations` renamed to
`leaf_estimation_iterations`»), the same setting (20.10/7). The model seed shifts the
author's seeds: seed 0 is the author's 200..205.

The feature list (lines 43–76) is typed in by hand; how the author chose it is not in the
script. Not carried over: the listing of ../input (line 16), tqdm and gc (no effect on the
model), the submission file (lines 98–102).

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric the
competition's normalized Gini on probabilities, predictions are labels at the training
part's class share (20.10/5).

Data: the competition's training frame as check-data built it (E65), cached as
<data_dir>/frame.parquet on first load.
"""

import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.pipeline import Pipeline

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "hireme/start-with-the-boost"
COMPETITION = "porto-seguro-safe-driver-prediction"
TASK = "binary"
TARGET = "target"
METRIC = "normalized_gini"
MSS_COLUMNS = ("ps_car_11_cat", "ps_calc_02", "ps_car_12")  # 20.10/4
# The CatBoost settings live inside the ensemble; mpfi moves them by name (PPS).
MODEL_PARAMS = ("depth", "l2_leaf_reg")
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))

TRAIN_FEATURES = [
    "ps_car_13", "ps_reg_03", "ps_ind_05_cat", "ps_ind_03", "ps_ind_15", "ps_reg_02",
    "ps_car_14", "ps_car_12", "ps_car_01_cat", "ps_car_07_cat", "ps_ind_17_bin",
    "ps_car_03_cat", "ps_reg_01", "ps_car_15", "ps_ind_01", "ps_ind_16_bin", "ps_ind_07_bin",
    "ps_car_06_cat", "ps_car_04_cat", "ps_ind_06_bin", "ps_car_09_cat", "ps_car_02_cat",
    "ps_ind_02_cat", "ps_car_11", "ps_car_05_cat", "ps_ind_08_bin", "ps_car_08_cat",
    "ps_ind_09_bin", "ps_ind_04_cat", "ps_ind_18_bin", "ps_ind_12_bin", "ps_ind_14",
]


def _filled(X: pd.DataFrame) -> pd.DataFrame:
    filled = X.replace(-1, np.nan).fillna(999)
    return filled.drop(columns=filled.columns[filled.columns.str.startswith("ps_calc_")])


class AuthorPrepare(BaseEstimator, TransformerMixin):
    """Lines 20–38 and 78–79: the dtypes come from the training part."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorPrepare":
        filled = _filled(X)
        self.floats_ = list(filled.select_dtypes(include=["float64"]).columns)
        # The author skips the first two int64 columns of train, id and target.
        self.ints_ = [c for c in filled.select_dtypes(include=["int64"]).columns if c != "id"]
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = _filled(X)
        for c in self.floats_:
            df[c] = df[c].astype(np.float32)
        for c in self.ints_:
            df[c] = df[c].astype(np.int8)
        return df[TRAIN_FEATURES]


class CatBoostEnsemble(ClassifierMixin, BaseEstimator):
    """Lines 86–92: six CatBoost models, the mean of their probabilities."""

    def __init__(self, n_models: int = 6, depth: int = 6, l2_leaf_reg: float = 23,
                 random_state: int = 0) -> None:
        self.n_models = n_models
        self.depth = depth
        self.l2_leaf_reg = l2_leaf_reg
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y: Any) -> "CatBoostEnsemble":
        self.classes_ = np.unique(y)
        train_data = Pool(X, np.asarray(y))
        self.models_ = []
        for i in range(self.n_models):
            model = CatBoostClassifier(
                random_seed=self.random_state + i + 200, leaf_estimation_iterations=i + 1,
                leaf_estimation_method="Newton", learning_rate=0.057,
                l2_leaf_reg=self.l2_leaf_reg, depth=self.depth, od_pval=0.0000001,
                iterations=877, loss_function="Logloss", thread_count=N_JOBS, verbose=False,
                allow_writing_files=False,
            )
            self.models_.append(model.fit(train_data))
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        test_data = Pool(X)
        y_pred = 0.0
        for model in self.models_:
            y_pred += model.predict_proba(test_data)[:, 1]
        y_pred /= self.n_models
        return np.column_stack([1 - y_pred, y_pred])

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.classes_[(self.predict_proba(X)[:, 1] >= 0.5).astype(int)]


def normalized_gini(y: np.ndarray, p: np.ndarray) -> float:
    def gini(actual: np.ndarray, pred: np.ndarray) -> float:
        rows = np.asarray(np.c_[actual, pred, np.arange(len(actual))], dtype=float)
        rows = rows[np.lexsort((rows[:, 2], -rows[:, 1]))]
        return float((rows[:, 0].cumsum().sum() / rows[:, 0].sum() - (len(actual) + 1) / 2) / len(actual))

    return gini(y, p) / gini(y, y)


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    return Pipeline([("prepare", AuthorPrepare()), ("model", CatBoostEnsemble())])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    features = frame.drop(columns=[TARGET])
    pipeline.fit(features.loc[~test], frame.loc[~test, TARGET])
    probabilities = pipeline.predict_proba(features.loc[test])[:, 1]
    metric = normalized_gini(frame.loc[test, TARGET].to_numpy(), probabilities)
    labels = kaggle.labels_at_share(probabilities, float(frame.loc[~test, TARGET].mean()))
    return RunResult(float(metric), frame.index[test].to_numpy(), labels)
