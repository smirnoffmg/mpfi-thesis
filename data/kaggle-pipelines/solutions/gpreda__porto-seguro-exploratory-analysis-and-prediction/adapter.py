"""CES adapter: Kaggle kernel gpreda/porto-seguro-exploratory-analysis-and-prediction (E70).

porto-seguro-safe-driver-prediction: whether a driver files a claim next year. The
notebook's stacking model re-expressed as a scikit-learn Pipeline; the notebook is not
executed. Cell numbers are those of the .ipynb.

  drop    — the ps_calc_ columns (cell 68), ps_car_03_cat and ps_car_05_cat (cell 70), id.
  encode  — ps_car_11_cat target-encoded with the training target, min_samples_leaf 100,
            smoothing 10, multiplicative noise 0.01, on training rows first and holdout
            rows after, then moved to the last column (cells 71, 73).
  missing — -1 becomes NaN on both parts (cell 77).
  model   — undersampling of target 0 to an a priori of 0.10 with shuffle(random_state=314)
            (cell 75, moved inside fit because it needs the target; it does not interact
            with cell 77); get_dummies of the _cat columns on each part apart (cell 79);
            three-fold stacking (cells 85, 91, 93) of three LGBMClassifier and one
            XGBClassifier (cells 87, 89) by LogisticRegression(), folds with
            random_state=314; each base model's test prediction is the mean over its folds.

Seeds, offset mapping: run seed s gives LightGBM seed 314+s, xgboost seed 0+s (library
default) and the noise of cell 71 RandomState(s). Seed 0 is the author's run; the fold and
undersampling seeds 314 stay fixed.

Not carried over: EDA and plots (cells 7-65), metadata (cell 14; it feeds nothing), the
printed cross_val_score of each fold and of the stacker (cell 85; clones, nothing of them
reaches the submission), the submission file (cell 95).

Behaviour on today's libraries (20.10/7), the same as the E71 check gives the original:
get_dummies returns bool, so np.array of the frame has dtype object, and both boosters take
it; xgboost ignores the author's num_threads key, so the adapter sets n_jobs and the
original nthread; Imputer, imported and never called, is gone from scikit-learn.
LogisticRegression() and the boosters use today's defaults.

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), the
competition's normalized Gini, predictions are labels at the training part's class share
(20.10/5).
"""

import os
from copy import deepcopy
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.utils import shuffle
from xgboost import XGBClassifier

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "gpreda/porto-seguro-exploratory-analysis-and-prediction"
COMPETITION = "porto-seguro-safe-driver-prediction"
TASK = "binary"
TARGET = "target"
METRIC = "normalized_gini"
MSS_COLUMNS = ("ps_car_11_cat", "ps_calc_02", "ps_car_12")  # 20.10/4
# The boosters are built in fit, out of reach; mpfi moves these two by name (PPS).
MODEL_PARAMS = ("desired_apriori", "n_splits")
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))
DROPPED = ("ps_car_03_cat", "ps_car_05_cat", "id")
ENCODED = "ps_car_11_cat"
LGB_SEED = 314

LGB_PARAMS = (
    {"learning_rate": 0.02, "n_estimators": 650, "max_bin": 10, "subsample": 0.8,
     "subsample_freq": 10, "colsample_bytree": 0.8, "min_child_samples": 500},
    {"n_estimators": 1090, "learning_rate": 0.02, "colsample_bytree": 0.3, "subsample": 0.7,
     "subsample_freq": 2, "num_leaves": 16},
    {"n_estimators": 1100, "max_depth": 4, "learning_rate": 0.02},
)
XGB_PARAMS = {"objective": "binary:logistic", "learning_rate": 0.04, "n_estimators": 490,
              "max_depth": 4, "subsample": 0.9, "colsample_bytree": 0.9, "min_child_weight": 10}


class DropColumns(BaseEstimator, TransformerMixin):
    def fit(self, X: pd.DataFrame, y: Any = None) -> "DropColumns":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        calc = [c for c in X.columns if c.startswith("ps_calc_")]
        return X.drop(columns=[*calc, *DROPPED])


class NoisyTargetEncode(BaseEstimator, TransformerMixin):
    """Cell 71. The noise comes from one stream, training rows first, as the author's global numpy."""

    def __init__(self, min_samples_leaf: int = 100, smoothing: int = 10,
                 noise_level: float = 0.01, random_state: int = 0) -> None:
        self.min_samples_leaf = min_samples_leaf
        self.smoothing = smoothing
        self.noise_level = noise_level
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y: Any) -> "NoisyTargetEncode":
        target = pd.Series(np.asarray(y), index=X.index, name=TARGET)
        temp = pd.concat([X[ENCODED], target], axis=1)
        averages = temp.groupby(by=ENCODED)[TARGET].agg(["mean", "count"])
        weight = 1 / (1 + np.exp(-(averages["count"] - self.min_samples_leaf) / self.smoothing))
        self.prior_ = target.mean()
        self.averages_ = (self.prior_ * (1 - weight) + averages["mean"] * weight).rename("average")
        self.rng_ = np.random.RandomState(self.random_state)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        encoded = pd.merge(
            X[ENCODED].reset_index(drop=True).to_frame(ENCODED),
            self.averages_.reset_index(),
            on=ENCODED,
            how="left",
        )["average"].fillna(self.prior_)
        noisy = encoded.to_numpy() * (1 + self.noise_level * self.rng_.randn(len(encoded)))
        out = X.drop(columns=[ENCODED])
        out[ENCODED + "_te"] = noisy
        return out


class MissingToNaN(BaseEstimator, TransformerMixin):
    def fit(self, X: pd.DataFrame, y: Any = None) -> "MissingToNaN":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return X.replace(-1, np.nan)


def _dummified(X: pd.DataFrame, cat_features: list[str]) -> pd.DataFrame:
    for column in cat_features:
        temp = pd.get_dummies(pd.Series(X[column]))
        X = pd.concat([X, temp], axis=1)
        X = X.drop([column], axis=1)
    return X


def _base_models(seed: int) -> list[Any]:
    lgbs = [LGBMClassifier(**params, seed=LGB_SEED + seed, num_threads=N_JOBS, verbose=-1)
            for params in LGB_PARAMS]
    return [*lgbs, XGBClassifier(**XGB_PARAMS, random_state=seed, n_jobs=N_JOBS)]


class UndersampledStack(ClassifierMixin, BaseEstimator):
    """Cells 75, 79, 85-93: the author's Ensemble on the undersampled training part."""

    def __init__(self, desired_apriori: float = 0.10, n_splits: int = 3,
                 random_state: int = 0) -> None:
        self.desired_apriori = desired_apriori
        self.n_splits = n_splits
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y: Any) -> "UndersampledStack":
        y = pd.Series(np.asarray(y), index=X.index)
        self.classes_ = np.unique(y)
        idx_0, idx_1 = y[y == 0].index, y[y == 1].index
        rate = ((1 - self.desired_apriori) * len(idx_1)) / (len(idx_0) * self.desired_apriori)
        kept = shuffle(idx_0, random_state=314, n_samples=int(rate * len(idx_0)))
        rows = list(kept) + list(idx_1)
        X = X.loc[rows].reset_index(drop=True)
        y = y.loc[rows].to_numpy()
        self.cat_features_ = [c for c in X.columns if c.endswith("cat")]
        matrix = np.array(_dummified(X, self.cat_features_))
        folds = list(StratifiedKFold(n_splits=self.n_splits, shuffle=True,
                                     random_state=314).split(matrix, y))
        models = _base_models(self.random_state)
        S_train = np.zeros((matrix.shape[0], len(models)))
        self.fitted_: list[list[Any]] = []
        for i, model in enumerate(models):
            per_fold = []
            for train_idx, test_idx in folds:
                model.fit(matrix[train_idx], y[train_idx])
                S_train[test_idx, i] = model.predict_proba(matrix[test_idx])[:, 1]
                per_fold.append(deepcopy(model))
            self.fitted_.append(per_fold)
        self.stacker_ = LogisticRegression().fit(S_train, y)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        matrix = np.array(_dummified(X, self.cat_features_))
        S_test = np.column_stack([
            # float64 as the author's S_test_i: xgboost's float32 would be averaged in float32.
            np.mean([m.predict_proba(matrix)[:, 1].astype(np.float64) for m in per_fold], axis=0)
            for per_fold in self.fitted_
        ])
        return self.stacker_.predict_proba(S_test)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.classes_[(self.predict_proba(X)[:, 1] >= 0.5).astype(int)]


def _gini(y: np.ndarray, p: np.ndarray) -> float:
    rows = np.asarray(np.c_[y, p, np.arange(len(y))], dtype=float)
    rows = rows[np.lexsort((rows[:, 2], -rows[:, 1]))]
    return float((rows[:, 0].cumsum().sum() / rows[:, 0].sum() - (len(y) + 1) / 2) / len(y))


def normalized_gini(y: np.ndarray, p: np.ndarray) -> float:
    return _gini(y, p) / _gini(y, y)


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    return Pipeline([
        ("drop", DropColumns()),
        ("encode", NoisyTargetEncode()),
        ("missing", MissingToNaN()),
        ("model", UndersampledStack()),
    ])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    features = frame.drop(columns=[TARGET])
    train = features.loc[~test].reset_index(drop=True)
    pipeline.fit(train, frame.loc[~test, TARGET].to_numpy())
    probabilities = pipeline.predict_proba(features.loc[test].reset_index(drop=True))[:, 1]
    y_held = frame.loc[test, TARGET].to_numpy()
    labels = kaggle.labels_at_share(probabilities, float(frame.loc[~test, TARGET].mean()))
    metric = normalized_gini(y_held, probabilities)
    return RunResult(float(metric), frame.index[test].to_numpy(), labels)
