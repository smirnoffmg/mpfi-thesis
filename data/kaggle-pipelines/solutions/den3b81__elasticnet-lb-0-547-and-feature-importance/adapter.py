"""CES adapter: Kaggle kernel den3b81/elasticnet-lb-0-547-and-feature-importance (E70, 01.11.2026).

mercedes-benz-greener-manufacturing: the time a car spends on the test bench. The
notebook's model re-expressed as a scikit-learn Pipeline; the notebook is not executed.
Cell numbers are those of elasticnet-lb-0-547-and-feature-importance.ipynb.

  dummies   — one-hot of X0, X1, X2, X3, X4, X5, X6, X8 (pd.get_dummies, prefix the
              column, separator "_") appended after the binary columns, the eight text
              columns and ID dropped (cells 4–5); like the author's train/test
              concatenation it is fitted on every row at once, training part first.
  normalize — what normalize=True did inside the author's ElasticNetCV and ElasticNet
              (scikit-learn ≤ 1.1, `_preprocess_data`): columns centred by their mean on
              the training rows and divided by the l2 norm of the centred column
              (standard deviation × √n), constant columns left at scale 1.
  model     — ElasticNetCV(l1_ratio [.1, .5, .7, .9, .95, .99, .995, 1], eps 0.001,
              100 alphas, max_iter 2000, tol 1e-4, 5 unshuffled folds, cyclic) (cells
              8–9), then ElasticNet refitted on the training part with the chosen
              l1_ratio and alpha and max_iter set to the CV's n_iter_ (cell 12); its
              predictions are the author's submission (cell 15, commented out by him).

normalize was removed in scikit-learn 1.2 and n_alphas renamed alphas (20.10/7). The
author's normalize scaled each CV fold on that fold's training rows; here, and in the
E71 run of the original with the same patch, the scaling is fitted once on the whole
training part before the CV, the replacement scikit-learn's deprecation notice gives.
The refit, which makes the predictions, sees the same scaling as the author's. Nothing
is random (unshuffled folds, cyclic coordinate descent, random_state None), so the
model seed changes no prediction. Not carried over: printing of the data, alpha,
l1_ratio and training R² (cells 6, 10, 13), the feature-importance plot (cell 17) and
the submission file.

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric R²
(the competition's), predictions are times.
"""

import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin
from sklearn.linear_model import ElasticNet, ElasticNetCV
from sklearn.metrics import r2_score
from sklearn.pipeline import Pipeline

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "den3b81/elasticnet-lb-0-547-and-feature-importance"
COMPETITION = "mercedes-benz-greener-manufacturing"
TASK = "regression"
TARGET = "y"
METRIC = "r2"
MSS_COLUMNS = ("X0", "X127", "X314")  # 20.10/4
SPLIT_SEED = kaggle.SPLIT_SEED
CATEGORICAL = ["X0", "X1", "X2", "X3", "X4", "X5", "X6", "X8"]

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))


class AuthorDummies(BaseEstimator, TransformerMixin):
    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorDummies":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        all_df = X
        categorical = [f for f in CATEGORICAL if f in all_df.columns]
        for f in categorical:
            dummies = pd.get_dummies(all_df[f], prefix=f, prefix_sep='_')
            all_df = pd.concat([all_df, dummies], axis=1)
        all_df = all_df.drop(categorical, axis=1)
        return all_df.drop(columns=["ID"], errors="ignore").astype(float)


class Normalize(BaseEstimator, TransformerMixin):
    """normalize=True of scikit-learn ≤ 1.1 (`_preprocess_data`, `_is_constant_feature`)."""

    def fit(self, X: Any, y: Any = None) -> "Normalize":
        X = np.asarray(X, dtype=float)
        n = X.shape[0]
        self.mean_ = X.mean(axis=0)
        var = X.var(axis=0)
        eps = np.finfo(float).eps
        constant = var <= n * eps * var + (n * self.mean_ * eps) ** 2
        self.scale_ = np.sqrt(var * n)
        self.scale_[constant] = 1.0
        return self

    def transform(self, X: Any) -> np.ndarray:
        return (np.asarray(X, dtype=float) - self.mean_) / self.scale_


class CVThenElasticNet(RegressorMixin, BaseEstimator):
    """Cells 8–12: alpha and l1_ratio by ElasticNetCV, then ElasticNet with them."""

    def __init__(self, l1_ratio: Any = (.1, .5, .7, .9, .95, .99, .995, 1), eps: float = 0.001,
                 n_alphas: int = 100, max_iter: int = 2000, tol: float = 0.0001, cv: int = 5) -> None:
        self.l1_ratio = l1_ratio
        self.eps = eps
        self.n_alphas = n_alphas
        self.max_iter = max_iter
        self.tol = tol
        self.cv = cv

    def fit(self, X: Any, y: Any) -> "CVThenElasticNet":
        cv_model = ElasticNetCV(l1_ratio=list(self.l1_ratio), eps=self.eps, alphas=self.n_alphas,
                                fit_intercept=True, precompute='auto', max_iter=self.max_iter,
                                tol=self.tol, cv=self.cv, copy_X=True, verbose=0, n_jobs=N_JOBS,
                                positive=False, random_state=None, selection='cyclic')
        cv_model.fit(X, y)
        self.cv_model_ = cv_model
        self.model_ = ElasticNet(l1_ratio=cv_model.l1_ratio_, alpha=cv_model.alpha_,
                                 max_iter=cv_model.n_iter_, fit_intercept=True)
        self.model_.fit(X, y)
        return self

    def predict(self, X: Any) -> np.ndarray:
        return np.asarray(self.model_.predict(X))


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
        ("dummies", AuthorDummies()),
        ("normalize", Normalize()),
        ("model", CVThenElasticNet()),
    ])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    train, held = frame.loc[~test], frame.loc[test]
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    prepare, model = pipeline[:1], pipeline[1:]
    features = prepare.fit_transform(pd.concat([train, held]).drop(columns=[TARGET]))
    model.fit(features.iloc[:len(train)], train[TARGET].to_numpy())
    predicted = model.predict(features.iloc[len(train):])
    return RunResult(float(r2_score(held[TARGET], predicted)), held.index.to_numpy(), predicted)
