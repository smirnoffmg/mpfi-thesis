"""CES adapter: Kaggle kernel frednavruzov/baselines-to-start-with-lb-0-56 (E70, 01.11.2026).

mercedes-benz-greener-manufacturing: the time a car spends on the test bench. The
notebook's XGBoost baseline re-expressed as a scikit-learn Pipeline; the notebook is not
executed. Cell numbers are those of baselines-to-start-with-lb-0-56.ipynb.

  labels    — every text column LabelEncoder-coded over the training and test values
              together (cell 3); like the author's train + test fit it is fitted on
              every row at once, training part first. Vocabulary only, no target.
  decompose — PCA(10, random_state 42) and FastICA(10, random_state 42) fitted on the
              training rows, ID and every coded column included (cell 5); their
              components appended as pca_1, ica_1, pca_2, ... in the author's order.
  model     — xgboost booster (eta 0.005, max_depth 4, subsample 0.95, reg:linear,
              rmse, base_score the training mean of y; cell 7): xgb.cv with its default
              3 folds over up to 500 rounds, stopping after 50, picks the number of
              rounds, then xgb.train on all training rows with that number.

The author sets no seed for xgboost, so cv folds and subsampling take xgboost's default 0;
the run's model seed s gives 42 + s to PCA and FastICA, s to the booster and to the cv
folds, so seed 0 is the author's run. The keys n_trees and silent of the author's params
are not xgboost parameters (xgboost 3 ignores them with a warning) and are left out.
Not carried over: the in-sample R² print (cell 8) and the submission file (cell 9).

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

NAME = "frednavruzov/baselines-to-start-with-lb-0-56"
COMPETITION = "mercedes-benz-greener-manufacturing"
TASK = "regression"
TARGET = "y"
METRIC = "r2"
MSS_COLUMNS = ("X0", "X127", "X314")  # 20.10/4
# The booster settings live inside the wrapper; mpfi moves them by name (PPS).
MODEL_PARAMS = ("max_depth", "eta")
SPLIT_SEED = kaggle.SPLIT_SEED
N_COMP = 10
AUTHOR_SEED = 42

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))


def _is_text(column: pd.Series) -> bool:
    return column.dtype == object or pd.api.types.is_string_dtype(column)


class AuthorLabels(BaseEstimator, TransformerMixin):
    """Cell 3: LabelEncoder per text column over all rows it is fitted on."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorLabels":
        self.encoders_ = {c: LabelEncoder().fit(list(X[c].values)) for c in X.columns if _is_text(X[c])}
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = X.copy()
        for column, encoder in self.encoders_.items():
            out[column] = encoder.transform(list(out[column].values))
        return out


class PcaIca(BaseEstimator, TransformerMixin):
    """Cell 5: ten PCA and ten FastICA components appended, interleaved."""

    def __init__(self, n_comp: int = N_COMP, random_state: int = 0) -> None:
        self.n_comp = n_comp
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y: Any = None) -> "PcaIca":
        seed = AUTHOR_SEED + self.random_state
        self.pca_ = PCA(n_components=self.n_comp, random_state=seed).fit(X)
        self.ica_ = FastICA(n_components=self.n_comp, random_state=seed).fit(X)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        pca, ica = self.pca_.transform(X), self.ica_.transform(X)
        out = X.copy()
        for i in range(1, self.n_comp + 1):
            out['pca_' + str(i)] = pca[:, i - 1]
            out['ica_' + str(i)] = ica[:, i - 1]
        return out


class CvRoundsXGB(RegressorMixin, BaseEstimator):
    """Cell 7: rounds chosen by xgb.cv with early stopping, then xgb.train with them."""

    def __init__(self, eta: float = 0.005, max_depth: int = 4, subsample: float = 0.95,
                 num_boost_round: int = 500, early_stopping_rounds: int = 50,
                 random_state: int = 0) -> None:
        self.eta = eta
        self.max_depth = max_depth
        self.subsample = subsample
        self.num_boost_round = num_boost_round
        self.early_stopping_rounds = early_stopping_rounds
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y: Any) -> "CvRoundsXGB":
        y_train = pd.Series(np.asarray(y))
        self.params_ = {
            'eta': self.eta,
            'max_depth': self.max_depth,
            'subsample': self.subsample,
            'objective': 'reg:linear',
            'eval_metric': 'rmse',
            'base_score': np.mean(y_train),
            'seed': self.random_state,
            'nthread': N_JOBS,
        }
        dtrain = xgb.DMatrix(X, y_train)
        cv_result = xgb.cv(self.params_, dtrain, num_boost_round=self.num_boost_round,
                           early_stopping_rounds=self.early_stopping_rounds,
                           seed=self.random_state, verbose_eval=False)
        self.num_boost_rounds_ = len(cv_result)
        self.booster_ = xgb.train(self.params_, dtrain, num_boost_round=self.num_boost_rounds_)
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
    return Pipeline([("labels", AuthorLabels()), ("decompose", PcaIca()), ("model", CvRoundsXGB())])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    train, held = frame.loc[~test], frame.loc[test]
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    y = train[TARGET].to_numpy()
    prepare, model = pipeline[:1], pipeline[1:]
    features = prepare.fit_transform(pd.concat([train, held]).drop(columns=[TARGET]))
    model.fit(features.iloc[:len(train)], y)
    predicted = model.predict(features.iloc[len(train):])
    return RunResult(float(r2_score(held[TARGET], predicted)), held.index.to_numpy(), predicted)
