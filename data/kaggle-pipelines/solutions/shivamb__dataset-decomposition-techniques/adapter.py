"""CES adapter: Kaggle kernel shivamb/dataset-decomposition-techniques (E70, 02.11.2026).

santander-value-prediction-challenge: the value of a customer's transaction, scored by
RMSLE. The notebook's model re-expressed as a scikit-learn Pipeline; the notebook is not
executed. Cell numbers are those of dataset-decomposition-techniques.ipynb.

  decompose — ID and target dropped (cell 3); the training part standardized
              (StandardScaler, cell 5); the number of components is the smallest whose
              cumulative explained variance in a full PCA reaches 0.85 (cell 18); on the
              standardized training part: PCA and TruncatedSVD with that many components
              (cells 22, 25), FastICA 30 (cell 27), FactorAnalysis 30 (cell 29),
              GaussianRandomProjection 30 eps 0.1 (cell 33), SparseRandomProjection 30
              eps 0.1 (cell 35); the first 30 components of each are appended as
              pca_1..30, svd_, ica_, fa_, grp_, srp_ (cell 39). The holdout is standardized
              by a StandardScaler fitted on the holdout itself, as the author does with
              test (cell 53), then put through the fitted decompositions (cells 53, 55):
              `transform` always scales the rows it is given by their own mean and std.
  model     — feature selection: RandomForestRegressor (n_jobs -1, random_state 2018)
              fitted on every row of the training part, all columns, the raw target
              (cell 47); the 750 columns of highest importance, in the author's
              sort_values order. LightGBM gbdt regression (lr 0.01, max_depth 16, 144
              leaves, feature_fraction 0.9, bagging_fraction 0.7 every 5, seed 2018) on
              log1p of the target over those columns, fitted on 80 % of the training part
              (train_test_split random_state 2018, cell 41), up to 3000 rounds, stopping
              after 100 on RMSE of the other 20 % (cell 49); expm1 of the prediction at
              the best iteration (cell 57).

Seeds: model_seed s moves the model's seeds by s, so s = 0 is the author's run: the forest
and LightGBM 2018 + s. The split LightGBM stops on keeps the author's random_state 2018,
as the accepted adapters keep the splits the author stops on. PCA (randomized solver at
this size), TruncatedSVD, FastICA and both random projections have no seed in the
notebook; here they get random_state s, and the E71 original gets random_state 0 (author
run) and 1 (noise run) the same way (decision 01.11 (a), original-env/patches.md).
FactorAnalysis keeps scikit-learn's default random_state 0, as the notebook does.

Behaviour on today's libraries (20.10/7), the same as the E71 check gives the original:
the forest's default is 100 trees today (10 in 2018), FastICA whitens to unit variance;
early stopping is the LightGBM 4 callback. LightGBM runs on CES_N_JOBS threads with
deterministic=True; the forest on CES_N_JOBS too (its importances do not depend on it).

Not carried over: EDA and plots (cells 7–16, 20, plot calls), the eigen decomposition of
the covariance (cell 16, plot only), NMF (cell 31, plot only), t-SNE (cell 37, plot only),
the two comparison models without selection (cells 43, 45: their predictions are not
used; cell 43 only supplies `params`), the submission file (cell 57).

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
RMSLE of the target, predictions in the target's scale.

Data: the competition's training frame as check-data built it (E65), cached as
<data_dir>/frame.parquet on first load.
"""

import os
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin
from sklearn.decomposition import PCA, FactorAnalysis, FastICA, TruncatedSVD
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.random_projection import GaussianRandomProjection, SparseRandomProjection

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "shivamb/dataset-decomposition-techniques"
COMPETITION = "santander-value-prediction-challenge"
TASK = "regression"
TARGET = "target"
METRIC = "rmsle"
MSS_COLUMNS = ("f190486d6", "024c577b9", "5c6487af1")  # 20.10/4
# The LightGBM settings live inside the wrapper; mpfi moves them by name (PPS).
MODEL_PARAMS = ("max_depth", "num_leaves")
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))
AUTHOR_SEED = 2018
N_COMP = 30
FLAGS = ("pca", "svd", "ica", "fa", "grp", "srp")


def _get_number_components(model: PCA, threshold: float) -> int:
    explained_variance = 0.0
    components = 0
    for var in model.explained_variance_ratio_:
        explained_variance += var
        components += 1
        if explained_variance >= threshold:
            break
    return components


class Decompositions(BaseEstimator, TransformerMixin):
    """Cells 3–39 on the training part, cells 51–55 on any other rows."""

    def __init__(self, threshold: float = 0.85, n_comp: int = N_COMP, random_state: int = 0) -> None:
        self.threshold = threshold
        self.n_comp = n_comp
        self.random_state = random_state

    @staticmethod
    def _values(X: pd.DataFrame) -> pd.DataFrame:
        return X.drop(columns=["ID"], errors="ignore")

    def _append(self, X: pd.DataFrame, decomposed: list[np.ndarray]) -> pd.DataFrame:
        added = {
            f"{flag}_{i}": d[:, i - 1]
            for flag, d in zip(FLAGS, decomposed)
            for i in range(1, self.n_comp + 1)
        }
        return pd.concat([X, pd.DataFrame(added, index=X.index)], axis=1)

    def fit_transform(self, X: pd.DataFrame, y: Any = None, **_: Any) -> pd.DataFrame:
        train = self._values(X)
        standardized = StandardScaler().fit_transform(train.values)
        components = _get_number_components(PCA().fit(standardized), self.threshold)
        rs = self.random_state
        self.models_ = [
            PCA(n_components=components, random_state=rs),
            TruncatedSVD(n_components=components, random_state=rs),
            FastICA(n_components=self.n_comp, random_state=rs),
            FactorAnalysis(n_components=self.n_comp),
            GaussianRandomProjection(n_components=self.n_comp, eps=0.1, random_state=rs),
            SparseRandomProjection(n_components=self.n_comp, eps=0.1, random_state=rs),
        ]
        self.columns_ = list(train.columns)
        return self._append(train, [m.fit_transform(standardized) for m in self.models_])

    def fit(self, X: pd.DataFrame, y: Any = None) -> "Decompositions":
        self.fit_transform(X, y)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        test = self._values(X)
        standardized = StandardScaler().fit_transform(test[self.columns_].values)
        return self._append(test, [m.transform(standardized) for m in self.models_])


class SelectedLightGBM(RegressorMixin, BaseEstimator):
    """Cells 41, 43 (params), 47, 49, 57: forest-selected columns, early-stopped LightGBM."""

    def __init__(self, n_features: int = 750, max_depth: int = 16, num_leaves: int = 144,
                 num_boost_round: int = 3000, stopping_rounds: int = 100,
                 valid_seed: int = AUTHOR_SEED, random_state: int = 0) -> None:
        self.n_features = n_features
        self.max_depth = max_depth
        self.num_leaves = num_leaves
        self.num_boost_round = num_boost_round
        self.stopping_rounds = stopping_rounds
        self.valid_seed = valid_seed
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y: Any) -> "SelectedLightGBM":
        target = pd.Series(np.asarray(y, dtype=float), index=X.index)
        seed = AUTHOR_SEED + self.random_state
        forest = RandomForestRegressor(n_jobs=N_JOBS, random_state=seed)
        forest.fit(X, target)
        importances_df = pd.DataFrame({'importance': forest.feature_importances_,
                                       'feature': list(X.columns)})
        importances_df = importances_df.sort_values(by=['importance'], ascending=[False])
        self.features_ = list(importances_df[:self.n_features]['feature'].values)

        target_log = np.log1p(target.values)
        train_x, val_x, train_y, val_y = train_test_split(
            X, target_log, test_size=0.20, random_state=self.valid_seed)
        params = {'learning_rate': 0.01, 'max_depth': self.max_depth, 'boosting': 'gbdt',
                  'objective': 'regression', 'metric': 'rmse', 'is_training_metric': True,
                  'num_leaves': self.num_leaves, 'feature_fraction': 0.9,
                  'bagging_fraction': 0.7, 'bagging_freq': 5, 'seed': seed,
                  'num_threads': N_JOBS, 'deterministic': True, 'verbose': -1}
        train_X = lgb.Dataset(train_x[self.features_], label=train_y)
        val_X = lgb.Dataset(val_x[self.features_], label=val_y)
        self.booster_ = lgb.train(params, train_X, self.num_boost_round, valid_sets=[val_X],
                                  callbacks=[lgb.early_stopping(self.stopping_rounds, verbose=False)])
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return np.expm1(self.booster_.predict(X[self.features_],
                                              num_iteration=self.booster_.best_iteration))


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    return Pipeline([("decompose", Decompositions()), ("model", SelectedLightGBM())])


def rmsle(y: Any, y0: Any) -> float:
    return float(np.sqrt(np.mean(np.power(np.log1p(y) - np.log1p(y0), 2))))


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    train, held = frame.loc[~test], frame.loc[test]
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    pipeline.fit(train.drop(columns=[TARGET]), train[TARGET].to_numpy(dtype=float))
    predicted = pipeline.predict(held.drop(columns=[TARGET]))
    return RunResult(rmsle(held[TARGET], predicted), held.index.to_numpy(), predicted)
