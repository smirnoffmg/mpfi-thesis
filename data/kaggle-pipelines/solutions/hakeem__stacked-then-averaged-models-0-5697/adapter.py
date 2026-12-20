"""CES adapter: Kaggle kernel hakeem/stacked-then-averaged-models-0-5697 (E70, 05.11.2026).

mercedes-benz-greener-manufacturing: the time a car spends on the test bench. The
kernel's script re-expressed as a scikit-learn Pipeline; the script itself is not
executed. Line numbers are those of stacked-then-averaged-models-0-5697.py.

  encode — every text column label-encoded over the training and test rows together
           (l. 48–53); like the author's fit on both lists it is fitted on every row at
           once, training part first.
  model  — Blend (l. 57–159):
           decompositions — TruncatedSVD, PCA, FastICA, GaussianRandomProjection(eps 0.1)
             and SparseRandomProjection(dense), 12 components each, fitted on the
             training rows (ID included, target left out) and appended to both tables in
             the author's order pca_i, ica_i, tsvd_i, grp_i, srp_i (l. 57–103);
           xgb — xgb.train with the author's dict (eta 0.0045, max_depth 4, subsample
             0.93, reg:linear, base_score the training mean, the unused n_trees and
             silent kept) for 1250 rounds on all columns (l. 117–135);
           stacked — make_pipeline of StackingEstimator(LassoLarsCV(normalize)), StackingEstimator(
             GradientBoostingRegressor(huber, lr 0.001, depth 3, max_features 0.55,
             min_samples_leaf 18, min_samples_split 14, subsample 0.7)) and LassoLarsCV on
             the columns before the decompositions (l. 86, 111–112, 139–148);
           the submission 0.75 · xgb + 0.25 · stacked (l. 159).

Seeds: the author fixes random_state 420 on the five decompositions, leaves
GradientBoostingRegressor unseeded (01.11 a) and xgboost at its default seed 0; here the
run's model seed goes to all seven. The author's column list is a set difference
(l. 86), whose order follows the process hash seed; here the order of the table
(01.11 a), the same fixed order as in the E71 original.

scikit-learn 1.4 removed LassoLarsCV(normalize=True); its documented replacement
make_pipeline(StandardScaler(with_mean=False), model) stands in for it, as in the E71
original (20.10/7). Strings are pandas 3 str columns, so the author's dtype == 'object'
test is extended to string dtypes, as in the E71 original (20.10/7).

Not carried over: the R² of the in-sample blend 0.2855/0.7145 (l. 152–153, printing only)
and the submission file (l. 157–160).

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric R²
(the competition's), predictions are times.
"""

import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin, TransformerMixin, clone
from sklearn.decomposition import PCA, FastICA, TruncatedSVD
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import LassoLarsCV
from sklearn.metrics import r2_score
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.random_projection import GaussianRandomProjection, SparseRandomProjection
from sklearn.utils import check_array

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "hakeem/stacked-then-averaged-models-0-5697"
COMPETITION = "mercedes-benz-greener-manufacturing"
TASK = "regression"
TARGET = "y"
METRIC = "r2"
MSS_COLUMNS = ("X0", "X127", "X314")  # 20.10/4
SPLIT_SEED = kaggle.SPLIT_SEED
N_COMP = 12

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))

XGB_PARAMS = {
    'n_trees': 520,
    'eta': 0.0045,
    'max_depth': 4,
    'subsample': 0.93,
    'objective': 'reg:linear',
    'eval_metric': 'rmse',
    'silent': 1,
}


class StackingEstimator(BaseEstimator, TransformerMixin):
    """The author's class (l. 24–42)."""

    def __init__(self, estimator: Any = None) -> None:
        self.estimator = estimator

    def fit(self, X: Any, y: Any = None, **fit_params: Any) -> "StackingEstimator":
        self.estimator.fit(X, y, **fit_params)
        return self

    def transform(self, X: Any) -> np.ndarray:
        X = check_array(X)
        X_transformed = np.copy(X)
        if issubclass(self.estimator.__class__, ClassifierMixin) and hasattr(self.estimator, 'predict_proba'):
            X_transformed = np.hstack((self.estimator.predict_proba(X), X))
        X_transformed = np.hstack((np.reshape(self.estimator.predict(X), (-1, 1)), X_transformed))
        return X_transformed


class AuthorLabelEncode(BaseEstimator, TransformerMixin):
    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorLabelEncode":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        for c in X.columns:
            if X[c].dtype == 'object' or pd.api.types.is_string_dtype(X[c]):
                X[c] = LabelEncoder().fit_transform(list(X[c].values))
        return X


class XGBTrain(RegressorMixin, BaseEstimator):
    """The author's xgb.train call (l. 117–135); base_score is the training mean."""

    def __init__(self, params: dict[str, Any] | None = None, num_boost_round: int = 1250,
                 random_state: int = 0) -> None:
        self.params = params
        self.num_boost_round = num_boost_round
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y: Any) -> "XGBTrain":
        params = dict(self.params or {}, base_score=float(np.mean(y)), seed=self.random_state,
                      nthread=N_JOBS)
        self.booster_ = xgb.train(dict(params, silent=0), xgb.DMatrix(X, y),
                                  num_boost_round=self.num_boost_round)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return np.asarray(self.booster_.predict(xgb.DMatrix(X)))


class Blend(RegressorMixin, BaseEstimator):
    """Decompositions appended (l. 57–103), xgb on all columns, the stack on the raw ones, 0.75/0.25."""

    def __init__(self, tsvd: Any = None, pca: Any = None, ica: Any = None, grp: Any = None,
                 srp: Any = None, xgb_model: Any = None, stacked: Any = None,
                 weights: tuple[float, float] = (0.75, 0.25)) -> None:
        self.tsvd = tsvd
        self.pca = pca
        self.ica = ica
        self.grp = grp
        self.srp = srp
        self.xgb_model = xgb_model
        self.stacked = stacked
        self.weights = weights

    def _with_components(self, X: pd.DataFrame) -> pd.DataFrame:
        results = {name: d.transform(X) for name, d in self.decompositions_}
        out = X.copy()
        for i in range(1, N_COMP + 1):
            for name in ("pca", "ica", "tsvd", "grp", "srp"):
                out[f"{name}_{i}"] = results[name][:, i - 1]
        return out

    def fit(self, X: pd.DataFrame, y: Any) -> "Blend":
        self.columns_ = list(X.columns)
        self.decompositions_ = [(name, clone(getattr(self, name)).fit(X))
                                for name in ("tsvd", "pca", "ica", "grp", "srp")]
        self.xgb_ = clone(self.xgb_model).fit(self._with_components(X), y)
        self.stacked_ = clone(self.stacked).fit(X[self.columns_].values, y)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        y_pred = self.xgb_.predict(self._with_components(X[self.columns_]))
        results = self.stacked_.predict(X[self.columns_].values)
        return y_pred * self.weights[0] + results * self.weights[1]


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    stacked = make_pipeline(
        StackingEstimator(estimator=make_pipeline(StandardScaler(with_mean=False), LassoLarsCV())),
        StackingEstimator(estimator=GradientBoostingRegressor(
            learning_rate=0.001, loss="huber", max_depth=3, max_features=0.55,
            min_samples_leaf=18, min_samples_split=14, subsample=0.7)),
        LassoLarsCV(),
    )
    blend = Blend(
        tsvd=TruncatedSVD(n_components=N_COMP, random_state=420),
        pca=PCA(n_components=N_COMP, random_state=420),
        ica=FastICA(n_components=N_COMP, random_state=420),
        grp=GaussianRandomProjection(n_components=N_COMP, eps=0.1, random_state=420),
        srp=SparseRandomProjection(n_components=N_COMP, dense_output=True, random_state=420),
        xgb_model=XGBTrain(dict(XGB_PARAMS)),
        stacked=stacked,
    )
    return Pipeline([("encode", AuthorLabelEncode()), ("model", blend)])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    train, held = frame.loc[~test], frame.loc[test]
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    y = train[TARGET].to_numpy()
    prepare, model = pipeline[:-1], pipeline.steps[-1][1]
    features = prepare.fit_transform(pd.concat([train, held]).drop(columns=[TARGET]))
    model.fit(features.iloc[:len(train)], y)
    predicted = model.predict(features.iloc[len(train):])
    return RunResult(float(r2_score(held[TARGET], predicted)), held.index.to_numpy(), predicted)
