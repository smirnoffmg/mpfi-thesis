"""CES adapter: Kaggle kernel msahamed/safe-driver-prediction-top-1-lightgbm-0-29132 (E70, 04.11.2026).

porto-seguro-safe-driver-prediction: whether a driver files a claim within a year. The
notebook's model re-expressed as a scikit-learn Pipeline; the notebook is not executed.
Cell numbers are those of safe-driver-prediction-top-1-lightgbm-0-29132.ipynb.

  prep   — the author's preparation, applied to each part on its own as the author does
           to train and test (cells 2, 12, 19, 25): -1 read as missing (`na_values=-1`),
           `id` and the `ps_calc_*` columns dropped, every column with gaps filled with
           the mode of the part it is in, every `*cat` column replaced by its dummies
           (`pd.get_dummies` of that part, appended at the end in column order), and the
           result taken as a bare matrix (`np.array`, cell 29), so train and test columns
           meet by position.
  model  — the author's `Create_ensemble` (cells 29, 31–33): StratifiedKFold(5,
           shuffle, random_state 6); in each fold two LGBMClassifier are fitted on the
           other four folds — (lr 0.02, 700 trees, max_bin 15, subsample 0.8 every 10
           iterations, colsample_bytree 0.8, min_child_samples 800, scale_pos_weight 3)
           and (lr 0.02, 900 trees, max_bin 20, the same bagging, min_child_samples 600,
           scale_pos_weight 3); the test score is the mean over folds per model, then the
           mean of the two models (cell 33, the submission).

Seeds: the author's single `random_state = 6` (cell 0) seeds both the folds and the two
boosters. The fold seed stays 6, as an author-fixed fold seed does in the accepted
eikedehling (fold seed 2016); the boosters take the run's model seed. The author's
`np.random.seed(6)` feeds nothing the submission uses.

The holdout is filled with its own modes and encoded on its own, as the author does with
the Kaggle test. On the shared holdout every `*cat` column has the same levels in both
parts, so the matrices line up (198 columns each). A part that lacks a level, or gains
one, has a different width and LightGBM refuses it; the run then fails, as the original
would. The fill is a real assignment because the author's pandas wrote
`df[col].fillna(..., inplace=True)` through to the frame; pandas 3 does not (the
original's E71 run needed the same 20.10/7 patch).

Not carried over: plots, describe, the correlation heatmaps and missing-value tables
(cells 1, 4–10, 15–17, 21, 34–35), the category count of cell 23 (its `dummed_cols` is
never used), the Gini helpers of cell 27 and the out-of-fold Gini of each model that
`Create_ensemble` prints (cell 29: printed only, not submitted), the submission file.

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
normalized Gini, the competition's own; predictions are labels at the training part's
class share (20.10/5).
"""

import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "msahamed/safe-driver-prediction-top-1-lightgbm-0-29132"
COMPETITION = "porto-seguro-safe-driver-prediction"
TASK = "binary"
TARGET = "target"
METRIC = "normalized_gini"
MSS_COLUMNS = ("ps_car_11_cat", "ps_calc_02", "ps_car_12")  # 20.10/4; the author drops ps_calc_02
# The two boosters are built in fit, out of mpfi's sight; it moves these by name (PPS).
MODEL_PARAMS = ("n_splits",)
SPLIT_SEED = kaggle.SPLIT_SEED
FOLD_SEED = 6

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))

LGB_PARAMS = {'learning_rate': 0.02, 'n_estimators': 700, 'max_bin': 15, 'subsample': 0.8,
              'subsample_freq': 10, 'colsample_bytree': 0.8, 'min_child_samples': 800,
              'scale_pos_weight': 3}
LGB_PARAMS2 = {'learning_rate': 0.02, 'n_estimators': 900, 'max_bin': 20, 'subsample': 0.8,
               'subsample_freq': 10, 'colsample_bytree': 0.8, 'min_child_samples': 600,
               'scale_pos_weight': 3}


class AuthorPrep(BaseEstimator, TransformerMixin):
    """Cells 2, 12, 19, 25 on whatever part it is given, with that part's own statistics."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorPrep":
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        df = X.replace(-1, np.nan)
        col_to_drop = list(df.columns[df.columns.str.startswith('ps_calc_')])
        df = df.drop(col_to_drop, axis=1)
        for feature in list(df.drop(['id'], axis=1)):
            if df[feature].isnull().sum() > 0:
                df[feature] = df[feature].fillna(df[feature].mode()[0])
        df = df.drop(['id'], axis=1)
        cat_features = [a for a in df.columns if a.endswith('cat')]
        for column in cat_features:
            temp = pd.get_dummies(pd.Series(df[column]))
            df = pd.concat([df, temp], axis=1)
            df = df.drop([column], axis=1)
        return np.array(df)


class FoldEnsemble(ClassifierMixin, BaseEstimator):
    """Cell 29: each booster fitted on every fold split, its test scores averaged over folds."""

    def __init__(self, n_splits: int = 5, fold_seed: int = FOLD_SEED, random_state: int = 0) -> None:
        self.n_splits = n_splits
        self.fold_seed = fold_seed
        self.random_state = random_state

    def fit(self, X: np.ndarray, y: Any) -> "FoldEnsemble":
        X, y = np.array(X), np.array(y)
        self.classes_ = np.unique(y)
        folds = list(StratifiedKFold(n_splits=self.n_splits, shuffle=True,
                                     random_state=self.fold_seed).split(X, y))
        self.models_ = []
        for params in (LGB_PARAMS, LGB_PARAMS2):
            fitted = []
            for train_idx, _ in folds:
                clf = LGBMClassifier(**params, random_state=self.random_state, n_jobs=N_JOBS,
                                     verbose=-1)
                fitted.append(clf.fit(X[train_idx], y[train_idx]))
            self.models_.append(fitted)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        T = np.array(X)
        S_test = np.zeros((T.shape[0], len(self.models_)))
        for i, fitted in enumerate(self.models_):
            S_test_i = np.zeros((T.shape[0], len(fitted)))
            for j, clf in enumerate(fitted):
                S_test_i[:, j] = clf.predict_proba(T)[:, 1]
            S_test[:, i] = S_test_i.mean(axis=1)
        positive = S_test.mean(axis=1)
        return np.column_stack([1 - positive, positive])

    def predict(self, X: np.ndarray) -> np.ndarray:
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
    return Pipeline([("prep", AuthorPrep()), ("model", FoldEnsemble())])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    features = frame.drop(columns=[TARGET])
    pipeline.fit(features.loc[~test], frame.loc[~test, TARGET].to_numpy())
    probabilities = pipeline.predict_proba(features.loc[test])[:, 1]
    metric = normalized_gini(frame.loc[test, TARGET].to_numpy(), probabilities)
    labels = kaggle.labels_at_share(probabilities, float(frame.loc[~test, TARGET].mean()))
    return RunResult(float(metric), frame.index[test].to_numpy(), labels)
