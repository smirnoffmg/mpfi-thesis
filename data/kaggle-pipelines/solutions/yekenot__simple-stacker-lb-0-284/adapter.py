"""CES adapter: Kaggle kernel yekenot/simple-stacker-lb-0-284 (E70, full transfer, 03.11.2026).

porto-seguro-safe-driver-prediction: whether a driver files an insurance claim. The
script's stack re-expressed as a scikit-learn Pipeline; the script is not executed.
Line numbers are those of simple-stacker-lb-0-284.py.

  features — the author's preprocessing, kept as written (lines 21–50): id dropped,
             the ps_calc_* columns dropped, -1 replaced by NaN, every *_cat column
             replaced by pd.get_dummies of it (no prefix, no NaN column), appended at
             the end in the order of the cat columns. The author encodes train and
             test each on its own (lines 41–49); a Pipeline transform does the same,
             since the step keeps nothing from fit.
  model    — the author's Ensemble (lines 56–96): three LGBMClassifier base models
             (lines 99–126: lr 0.02, 650 trees, max_bin 10, subsample 0.8 every 10,
             colsample 0.8, min_child_samples 500; 1090 trees, colsample 0.3,
             subsample 0.7 every 2, 16 leaves; 1100 trees, depth 4; seed 99 in all),
             each fitted on the folds of StratifiedKFold(3, shuffle, random_state 2016)
             of the training rows; out-of-fold probabilities train a default
             LogisticRegression stacker (lines 201–209), and the test-side inputs of the
             stacker are each base model's probabilities averaged over its three fold
             models (lines 70–89).

The model seed is the LightGBM seed of all three base models (the author's 99); the
fold split keeps the author's random_state 2016, the logistic stacker has no seed.

Not carried over: the commented-out models and their parameters (lines 129–199) and
the unused imports of xgboost, catboost and rgf; the stacker's cross_val_score
(lines 91–92), which only prints and fits clones; printing; the submission file.

Behaviour on today's libraries (20.10/7), the same as the E71 check gives the original:
get_dummies returns bool columns, so np.array of the frame is an object array, which
LightGBM's and scikit-learn's input checks turn into float64, the values the author's
uint8 dummies gave; LogisticRegression's default solver is lbfgs (liblinear in 2017).

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
ROC AUC, predictions are labels at the training part's class share (20.10/5).
"""

import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin, clone
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "yekenot/simple-stacker-lb-0-284"
COMPETITION = "porto-seguro-safe-driver-prediction"
TASK = "binary"
TARGET = "target"
METRIC = "roc_auc"
MSS_COLUMNS = ("ps_car_11_cat", "ps_calc_02", "ps_car_12")  # 20.10/4
# The base models are built inside the stack; mpfi moves these settings by name (PPS).
MODEL_PARAMS = ("n_splits", "learning_rate")
SPLIT_SEED = kaggle.SPLIT_SEED
KEY = "id"
AUTHOR_SEED = 99

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))

LGB_PARAMS = (
    {'n_estimators': 650, 'max_bin': 10, 'subsample': 0.8, 'subsample_freq': 10,
     'colsample_bytree': 0.8, 'min_child_samples': 500},
    {'n_estimators': 1090, 'colsample_bytree': 0.3, 'subsample': 0.7, 'subsample_freq': 2,
     'num_leaves': 16},
    {'n_estimators': 1100, 'max_depth': 4},
)


class AuthorFeatures(BaseEstimator, TransformerMixin):
    """Lines 21–50 on one part: calc columns dropped, -1 as NaN, cat columns one-hot."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorFeatures":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.drop(columns=[KEY], errors="ignore")
        df = df.drop(df.columns[df.columns.str.startswith('ps_calc_')], axis=1)
        df = df.replace(-1, np.nan)
        cat_features = [a for a in df.columns if a.endswith('cat')]
        for column in cat_features:
            temp = pd.get_dummies(pd.Series(df[column]))
            df = pd.concat([df, temp], axis=1)
            df = df.drop([column], axis=1)
        return df


class Stacker(ClassifierMixin, BaseEstimator):
    """Lines 56–96 and 201–209: LightGBM fold models, logistic regression on their OOF scores."""

    def __init__(self, n_splits: int = 3, learning_rate: float = 0.02, fold_seed: int = 2016,
                 random_state: int = AUTHOR_SEED) -> None:
        self.n_splits = n_splits
        self.learning_rate = learning_rate
        self.fold_seed = fold_seed
        self.random_state = random_state

    def _base_models(self) -> list[LGBMClassifier]:
        return [LGBMClassifier(**params, learning_rate=self.learning_rate, seed=self.random_state,
                               n_jobs=N_JOBS, verbose=-1)
                for params in LGB_PARAMS]

    def fit(self, X: Any, y: Any) -> "Stacker":
        X = np.array(X)
        y = np.array(y)
        self.classes_ = np.unique(y)
        folds = list(StratifiedKFold(n_splits=self.n_splits, shuffle=True,
                                     random_state=self.fold_seed).split(X, y))
        base_models = self._base_models()
        S_train = np.zeros((X.shape[0], len(base_models)))
        self.fold_models_: list[list[LGBMClassifier]] = []
        for i, clf in enumerate(base_models):
            fitted = []
            for train_idx, test_idx in folds:
                model = clone(clf).fit(X[train_idx], y[train_idx])
                S_train[test_idx, i] = model.predict_proba(X[test_idx])[:, 1]
                fitted.append(model)
            self.fold_models_.append(fitted)
        self.stacker_ = LogisticRegression().fit(S_train, y)
        return self

    def predict_proba(self, X: Any) -> np.ndarray:
        T = np.array(X)
        S_test = np.zeros((T.shape[0], len(self.fold_models_)))
        for i, fitted in enumerate(self.fold_models_):
            S_test_i = np.zeros((T.shape[0], len(fitted)))
            for j, model in enumerate(fitted):
                S_test_i[:, j] = model.predict_proba(T)[:, 1]
            S_test[:, i] = S_test_i.mean(axis=1)
        return self.stacker_.predict_proba(S_test)

    def predict(self, X: Any) -> np.ndarray:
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
    return Pipeline([("features", AuthorFeatures()), ("model", Stacker())])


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
