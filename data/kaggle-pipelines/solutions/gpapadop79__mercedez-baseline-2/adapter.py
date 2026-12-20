"""CES adapter: Kaggle kernel gpapadop79/mercedez-baseline-2 (full transfer, 03.11.2026).

mercedes-benz-greener-manufacturing: the time a car spends on the test bench. The
kernel's script re-expressed as a scikit-learn Pipeline; the script itself is not
executed. Line numbers are those of mercedez-baseline-2.py.

  encode    — every text column (X0–X8) label encoded with the values of the training
              and test rows together (l. 11–16); like the author's train + test lists it
              is fitted on every row at once, training part first. ID stays a feature, as
              in the author's tables.
  decompose — PCA(12, random_state 42) and FastICA(12, random_state 42) fitted on the
              training rows (ID included, l. 33–40), their columns appended in the
              author's order pca_1, ica_1, pca_2, ica_2, … (l. 43–48); the training rows
              get fit_transform, the test rows transform, as the author calls them.
  model     — xgb.train with eta 0.005, max_depth 4, subsample 0.95, reg:linear, metric
              rmse, base_score the training mean of y, 1500 rounds (l. 53–54, 62–92).

The author's seed 42 of PCA and FastICA is the run's model seed here; xgb.train gets no
seed from the author, so the model seed is given to it too (decision 01.11 a), and the
E71 check runs the original with seed 42 in xgb.train for the author run. Not carried
over: TruncatedSVD (l. 28–30; its columns are commented out at l. 50–51, it changes no
prediction), the commented-out xgb.cv (l. 79–88), the training R² print (l. 96–97), the
shape print and the submission file (l. 102–103); 'n_trees' and 'silent' are not
parameters of today's xgboost and did nothing in the author's either (num_boost_round
sets the trees). The text check `dtype == 'object'` also takes pandas 3 string columns,
which the author's pandas read as object (20.10/7).

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric R²
(the competition's), predictions are times.
"""

import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin
from sklearn.decomposition import PCA, FastICA
from sklearn.metrics import r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "gpapadop79/mercedez-baseline-2"
COMPETITION = "mercedes-benz-greener-manufacturing"
TASK = "regression"
TARGET = "y"
METRIC = "r2"
MSS_COLUMNS = ("X0", "X127", "X314")  # 20.10/4
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))


def _is_text(column: pd.Series) -> bool:
    return column.dtype == "object" or pd.api.types.is_string_dtype(column)


class AuthorLabelEncode(BaseEstimator, TransformerMixin):
    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorLabelEncode":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = X.copy()
        for c in out.columns:
            if _is_text(out[c]):
                out[c] = LabelEncoder().fit_transform(list(out[c].values))
        return out


class Decompositions(BaseEstimator, TransformerMixin):
    def __init__(self, n_comp: int = 12, random_state: int = 42) -> None:
        self.n_comp = n_comp
        self.random_state = random_state

    def _append(self, X: pd.DataFrame, pca: np.ndarray, ica: np.ndarray) -> pd.DataFrame:
        out = X.copy()
        for i in range(1, self.n_comp + 1):
            out['pca_' + str(i)] = pca[:, i - 1]
            out['ica_' + str(i)] = ica[:, i - 1]
        return out

    def fit_transform(self, X: pd.DataFrame, y: Any = None, **params: Any) -> pd.DataFrame:
        self.pca_ = PCA(n_components=self.n_comp, random_state=self.random_state)
        self.ica_ = FastICA(n_components=self.n_comp, random_state=self.random_state)
        return self._append(X, self.pca_.fit_transform(X), self.ica_.fit_transform(X))

    def fit(self, X: pd.DataFrame, y: Any = None) -> "Decompositions":
        self.fit_transform(X)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return self._append(X, self.pca_.transform(X), self.ica_.transform(X))


class MeanBaseXGB(RegressorMixin, BaseEstimator):
    """The author's xgb.train call, starting from the training mean of y (l. 69)."""

    def __init__(self, eta: float = 0.005, max_depth: int = 4, subsample: float = 0.95,
                 num_boost_round: int = 1500, random_state: int = 0) -> None:
        self.eta = eta
        self.max_depth = max_depth
        self.subsample = subsample
        self.num_boost_round = num_boost_round
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y: Any) -> "MeanBaseXGB":
        params = {'eta': self.eta, 'max_depth': self.max_depth, 'subsample': self.subsample,
                  'objective': 'reg:linear', 'eval_metric': 'rmse',
                  'base_score': float(np.mean(y)), 'seed': self.random_state,
                  'nthread': N_JOBS}
        self.booster_ = xgb.train(params, xgb.DMatrix(X, np.asarray(y)),
                                  num_boost_round=self.num_boost_round)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.booster_.predict(xgb.DMatrix(X))


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    return Pipeline([("encode", AuthorLabelEncode()), ("decompose", Decompositions()),
                     ("model", MeanBaseXGB())])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    train, held = frame.loc[~test], frame.loc[test]
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    encode, rest = pipeline[:1], pipeline[1:]
    features = encode.fit_transform(pd.concat([train, held]).drop(columns=[TARGET]))
    rest.fit(features.iloc[:len(train)], train[TARGET].to_numpy())
    predicted = rest.predict(features.iloc[len(train):])
    return RunResult(float(r2_score(held[TARGET], predicted)), held.index.to_numpy(), predicted)
