"""CES adapter: Kaggle kernel siriuscorp/another-script (E70, 03.11.2026).

mercedes-benz-greener-manufacturing: the time a car spends on the test bench. The
kernel's script re-expressed as a scikit-learn Pipeline; the script itself is not
executed. Line numbers are those of another-script.py.

  encode    — every text column replaced in place by LabelEncoder codes, the encoder
              fitted on the training and test values together (l. 11–17); like the
              author's fit it sees every row at once, training part first. ID and the
              other columns stay as they are.
  decompose — twelve components each of TruncatedSVD, PCA, FastICA,
              GaussianRandomProjection (eps 0.1) and SparseRandomProjection (dense
              output), random_state 420, fitted on the training rows with ID still among
              the features (l. 23–51), appended as pca_i, ica_i, tsvd_i, grp_i, srp_i for
              i = 1..12 in that interleaved order (l. 53–68). The training rows get each
              method's fit_transform, the test rows its transform, as in the script.
  model     — XGBoost on every column but y, ID included: depth 4, eta 0.0045, subsample
              0.93, reg:linear, 1250 rounds, base_score the training mean of y
              (l. 70–71, 76–108), predicting the test rows (l. 116); xgb.train is called
              as XGBRegressor with the same settings.

Seeds: the author fixes 420 for the decompositions and leaves XGBoost at its default
seed 0. Here the run's model seed s gives the decompositions 420 + s and XGBoost s, so
seed 0 is the author's run. Threads: CES_N_JOBS (the author's default is all cores).

Not carried over: the shape print (l. 20), the training-set R² print (l. 111–113, the
model scored on its own training rows), the commented-out xgb.cv (l. 95–105) and the
submission file (l. 118–119). `n_trees` and `silent` are not xgboost parameters
(xgboost ignores them); `eval_metric` only names what a watchlist would print, and there
is none. Libraries are today's (20.10/7); FastICA whitens with today's default, as the
E71 check gives the original.

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric R²
(the competition's), predictions are times.
"""

import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.decomposition import PCA, FastICA, TruncatedSVD
from sklearn.metrics import r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder
from sklearn.random_projection import GaussianRandomProjection, SparseRandomProjection

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "siriuscorp/another-script"
COMPETITION = "mercedes-benz-greener-manufacturing"
TASK = "regression"
TARGET = "y"
METRIC = "r2"
MSS_COLUMNS = ("X0", "X127", "X314")  # 20.10/4
SPLIT_SEED = kaggle.SPLIT_SEED
AUTHOR_SEED = 420
N_COMP = 12

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))


class AuthorLabelEncoding(BaseEstimator, TransformerMixin):
    """l. 11–17: text columns as LabelEncoder codes over the values of every row given to fit."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorLabelEncoding":
        self.encoders_ = {
            c: LabelEncoder().fit(list(X[c].values))
            for c in X.columns
            if not pd.api.types.is_numeric_dtype(X[c])
        }
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        for c, lbl in self.encoders_.items():
            X[c] = lbl.transform(list(X[c].values))
        return X


class AuthorDecompositions(BaseEstimator, TransformerMixin):
    """l. 23–68: five decompositions of the features, appended interleaved."""

    def __init__(self, n_comp: int = N_COMP, random_state: int = 0) -> None:
        self.n_comp = n_comp
        self.random_state = random_state

    def _methods(self) -> list[tuple[str, Any]]:
        seed = AUTHOR_SEED + self.random_state
        return [
            ("pca", PCA(n_components=self.n_comp, random_state=seed)),
            ("ica", FastICA(n_components=self.n_comp, random_state=seed)),
            ("tsvd", TruncatedSVD(n_components=self.n_comp, random_state=seed)),
            ("grp", GaussianRandomProjection(n_components=self.n_comp, eps=0.1, random_state=seed)),
            ("srp", SparseRandomProjection(n_components=self.n_comp, dense_output=True,
                                           random_state=seed)),
        ]

    def _append(self, X: pd.DataFrame, results: dict[str, np.ndarray]) -> pd.DataFrame:
        X = X.copy()
        for i in range(1, self.n_comp + 1):
            for name, _ in self.methods_:
                X[name + '_' + str(i)] = results[name][:, i - 1]
        return X

    def fit_transform(self, X: pd.DataFrame, y: Any = None, **params: Any) -> pd.DataFrame:
        self.methods_ = self._methods()
        results = {name: method.fit_transform(X) for name, method in self.methods_}
        return self._append(X, results)

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorDecompositions":
        self.fit_transform(X, y)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return self._append(X, {name: method.transform(X) for name, method in self.methods_})


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    model = xgb.XGBRegressor(n_estimators=1250, learning_rate=0.0045, max_depth=4, subsample=0.93,
                             objective='reg:linear', eval_metric='rmse', random_state=0,
                             n_jobs=N_JOBS)
    return Pipeline([("encode", AuthorLabelEncoding()), ("decompose", AuthorDecompositions()),
                     ("model", model)])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    train, held = frame.loc[~test], frame.loc[test]
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    y = train[TARGET].to_numpy()
    if "model__base_score" in pipeline.get_params():
        pipeline.set_params(model__base_score=float(np.mean(y)))  # l. 71, 86
    encode, rest = pipeline[:1], pipeline[1:]
    features = encode.fit_transform(pd.concat([train, held]).drop(columns=[TARGET]))
    rest.fit(features.iloc[:len(train)], y)
    predicted = np.asarray(rest.predict(features.iloc[len(train):]))
    return RunResult(float(r2_score(held[TARGET], predicted)), held.index.to_numpy(), predicted)
