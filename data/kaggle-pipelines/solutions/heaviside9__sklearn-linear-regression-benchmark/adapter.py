"""CES adapter: Kaggle kernel heaviside9/sklearn-linear-regression-benchmark (E71 transfer, 04.11.2026).

prudential-life-insurance-assessment: the risk class (1–8) of a life insurance applicant.
The author's script is already a scikit-learn Pipeline; it is carried over with the
author's encoding in front. Line numbers are those of
original/sklearn-linear-regression-benchmark.py; the script is not executed.

  encode — pd.get_dummies of the author's categorical columns (lines 43–52, 75) over the
           training and test rows together, as the author concatenates them; gaps filled
           with the training rows' column means, the test rows too (lines 78, 81); the
           frame handed on as its .values (lines 132, 139, 148). Id is the index, not a
           feature (line 67). Like the author's concatenation, it is fitted on every row
           at once: the training part first, the holdout after (`first_part` rows).
  pca    — PCA(n_components=256) (line 127); the author seeds numpy's global generator
           with 11 (line 15) and passes no random_state, so the run's model seed is given
           here; on the full training part (895 columns, more than ten rows per column)
           scikit-learn 1.9 picks the covariance_eigh solver, which draws nothing, so the
           seed changes no prediction.
  reg    — LinearRegression used as a transformer (lines 120–124, 128).
  cal    — the author's Calibrator (lines 89–109, 129): a logistic warp 1 + 7/(1 + e^(−b−ax))
           fitted by fmin_powell from (0, 1) to maximise quadratic weighted kappa on the
           training rows, its output rounded and clipped to 1..8. scikit-learn 1.9 needs
           `__sklearn_is_fitted__` to see it fitted (20.10/7, same patch in the original).

Not carried over: the cross-validation score and the training kappa (lines 132–143,
printed only), the submission file (lines 150–152), the uncalibrated pipeline's
cross-validation and the histogram (lines 157–174, after the submission, a plot).

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
quadratic weighted kappa (the competition's), predictions are the classes.
"""

import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import fmin_powell
from scipy.sparse import coo_matrix
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression
from sklearn.metrics import cohen_kappa_score
from sklearn.pipeline import Pipeline

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "heaviside9/sklearn-linear-regression-benchmark"
COMPETITION = "prudential-life-insurance-assessment"
TASK = "ordinal"
TARGET = "Response"
METRIC = "quadratic_kappa"
MSS_COLUMNS = ("BMI", "Wt", "Medical_History_15")  # 20.10/4
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))

CATEGORICAL = (
    ["Product_Info_%d" % d for d in [1, 2, 3, 5, 6, 7]]
    + ["Employment_Info_%d" % d for d in [2, 3, 5]]
    + ["InsuredInfo_%d" % d for d in [1, 2, 3, 4, 5, 6, 7]]
    + ["Insurance_History_%d" % d for d in [1, 2, 3, 4, 7, 8, 9]]
    + ["Family_Hist_%d" % d for d in [1]]
    + ["Medical_History_%d" % d for d in
       [2, 3, 4, 5, 6, 7, 8, 9, 11, 12, 13, 14, 16, 17, 18, 19, 20, 21, 22, 23, 25, 26,
        27, 28, 29, 30, 31, 33, 34, 35, 36, 37, 38, 39, 40, 41]]
)


def kappa_weights(n: int) -> np.ndarray:
    s = np.linspace(1, n, n)
    return np.power(np.subtract.outer(s, s), 2.0) / np.power(np.subtract.outer(n, np.ones((n,))), 2)


def quadratic_weighted_kappa(a: Any, b: Any, n: int = 8) -> float:
    a = np.clip(a.astype('int32') - 1, 0, n - 1)
    b = np.clip(b.astype('int32') - 1, 0, n - 1)
    sa = coo_matrix((np.ones(len(a)), (np.arange(len(a)), a)), shape=(len(a), n))
    sb = coo_matrix((np.ones(len(b)), (np.arange(len(b)), b)), shape=(len(a), n))
    O = (sa.T.dot(sb)).toarray()  # noqa: E741
    E = np.outer(sa.sum(axis=0), sb.sum(axis=0))
    E = np.divide(E, np.sum(E)) * O.sum()
    W = kappa_weights(n)
    return 1.0 - np.multiply(O, W).sum() / np.multiply(E, W).sum()


def transform_output(y: Any) -> np.ndarray:
    return np.clip(np.round(y).astype('int32'), 1, 8)


class Calibrator(BaseEstimator, TransformerMixin):
    """Lines 92–109, as written."""

    def _warp(self, x: Any, b: float, a: float) -> Any:
        return 1.0 + 7.0 / (1.0 + np.exp(-b - a * x))

    def fit(self, x: Any, y: Any) -> "Calibrator":
        def obj(w: Any) -> float:
            r = transform_output(self._warp(x, *w))
            return -quadratic_weighted_kappa(y, r)
        params0 = np.array([0.0, 1.0])
        self.params = fmin_powell(obj, params0)
        return self

    # scikit-learn 1.9 checks the last step of a pipeline for fitted attributes ending in
    # "_"; `params` does not, so predict raised NotFittedError (the same patch is in the
    # original, patches.md).
    def __sklearn_is_fitted__(self) -> bool:
        return hasattr(self, 'params')

    def transform(self, x: Any) -> Any:
        return self._warp(x, *self.params)

    def predict(self, x: Any) -> np.ndarray:
        return transform_output(self.transform(x))


class LinearRegressionTransformer(LinearRegression, TransformerMixin):
    """Lines 120–124: LinearRegression in a non-final pipeline stage."""

    def transform(self, x: Any) -> Any:
        return self.predict(x)


class AuthorEncoding(BaseEstimator, TransformerMixin):
    """Lines 75–81 over every row; means of the first `first_part` rows (the training part)."""

    def __init__(self, first_part: int = 0) -> None:
        self.first_part = first_part

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorEncoding":
        return self

    def transform(self, X: pd.DataFrame) -> Any:
        encoded = pd.get_dummies(X, columns=CATEGORICAL)
        cut = self.first_part or len(encoded)
        return encoded.fillna(encoded.iloc[:cut].mean()).values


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
        ("encode", AuthorEncoding()),
        ("pca", PCA(n_components=256, random_state=0)),
        ("reg", LinearRegressionTransformer()),
        ("cal", Calibrator()),
    ])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    train, held = frame.loc[~test], frame.loc[test]
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    if "encode" in pipeline.named_steps:
        pipeline.set_params(encode__first_part=len(train))
    prepare, model = pipeline[:1], pipeline[1:]
    rows = prepare.fit_transform(pd.concat([train, held]).drop(columns=["Id", TARGET]))
    model.fit(rows[:len(train)], train[TARGET].to_numpy())
    predicted = model.predict(rows[len(train):])
    metric = cohen_kappa_score(held[TARGET], predicted, weights="quadratic")
    return RunResult(float(metric), held.index.to_numpy(), predicted)
