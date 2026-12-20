"""CES adapter: Kaggle kernel jiashenliu/lb-0-57-stack-lgblasgbdt-and-average-with-xgb (01.11.2026).

mercedes-benz-greener-manufacturing: the time a car spends on the test bench. The
kernel's script re-expressed as a scikit-learn Pipeline; the script itself is not
executed. Line numbers are those of lb-0-57-stack-lgblasgbdt-and-average-with-xgb.py.

  encode     — LabelEncoder of every text column over the training and test values
               together (l. 34–42); like the author's two tables it is fitted on every
               row at once, training part first.
  components — get_additional_features (l. 45–89), first call (l. 232): 12 components
               each of TruncatedSVD, PCA, FastICA, GaussianRandomProjection(eps 0.1) and
               SparseRandomProjection(dense), random_state 420, fitted on the training
               rows without ID (fit_transform there, transform on the test rows), added
               as tsvd_1, pca_1, ica_1, grp_1, srp_1, tsvd_2, … The `magic` column (mean
               y by X0, l. 81–88) is built on a merged copy but never used: the models'
               columns are list(test.columns) (l. 234), and test never gets it.
  model      — the average 0.75 · single XGBoost + 0.25 · stack (l. 329):
               stack — the training rows shuffled (sample frac 1, random_state 420,
                 l. 233), out-of-fold predictions on 5 unshuffled folds of
                 GradientBoostingRegressor(1000 trees, max_features 0.95, lr 0.005,
                 depth 4; l. 237), Lasso(alpha 5; l. 241) and LightGBM (l. 245–261:
                 lr 0.0045, bagging and feature fraction 0.95 with seeds 42, max_bin
                 100, depth 3; num_iterations 500 in the params overrides the 800
                 rounds), each refitted on all training rows for the test rows
                 (get_sklearn_stack_data l. 187–225, get_lgb_stack_data l. 142–184);
                 then xgb.train(eta 0.005, depth 2, reg:linear, base_score the training
                 mean, 900 rounds) on the columns gbdt, lgb, las (l. 263–300);
               single XGBoost — get_additional_features again with ID (l. 307): the five
                 decompositions refitted on ID, the label codes and the first call's
                 components and written over them; xgb.train(eta 0.0045, depth 4,
                 subsample 0.93, reg:linear, base_score the training mean, seed 42, 1250
                 rounds) on every column but y (l. 309–325).
               LB-probe values (l. 337–371) replace the prediction of 32 test IDs; no ID
               of the competition's training table is among them, so on the holdout it
               changes nothing. Kept as the author wrote it.

Seeds: the run's model seed s is added to the author's seeds (420 for the shuffle and
the decompositions, 42 for LightGBM and the single XGBoost), so s = 0 is the author's
run. GradientBoostingRegressor has no seed in the script (max_features 0.95 draws
features); it gets s (user decision 01.11 (a)); the E71 original gets 0 and, for its
noise run, 1. Lasso's random_state does nothing under cyclic selection. xgboost 3.4.1
does not know `silent` and `n_trees` (they did nothing in the author's xgboost either)
and they are left out; threads are CES_N_JOBS.

Not carried over: the ls of ../input (l. 26–27), the unused get_xgb_stack_data (l. 94–139),
the fold and in-bag R²/RMSE printing, the commented xgb.cv (l. 294–297) and the
submission file (l. 373).

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric R²
(the competition's), predictions are times.
"""

import os
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin, clone
from sklearn.decomposition import PCA, FastICA, TruncatedSVD
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import Lasso
from sklearn.metrics import r2_score
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder
from sklearn.random_projection import GaussianRandomProjection, SparseRandomProjection

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "jiashenliu/lb-0-57-stack-lgblasgbdt-and-average-with-xgb"
COMPETITION = "mercedes-benz-greener-manufacturing"
TASK = "regression"
TARGET = "y"
METRIC = "r2"
MSS_COLUMNS = ("X0", "X127", "X314")  # 20.10/4
SPLIT_SEED = kaggle.SPLIT_SEED
ID = "ID"

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))

LGB_PARAMS = {
    'objective': 'regression', 'metric': 'rmse', 'boosting': 'gbdt', 'learning_rate': 0.0045,
    'verbose': 0, 'num_iterations': 500, 'bagging_fraction': 0.95, 'bagging_freq': 1,
    'bagging_seed': 42, 'feature_fraction': 0.95, 'feature_fraction_seed': 42, 'max_bin': 100,
    'max_depth': 3, 'num_rounds': 800,
}
META_PARAMS = {'eta': 0.005, 'max_depth': 2, 'objective': 'reg:linear', 'eval_metric': 'rmse'}
XGB_PARAMS = {'eta': 0.0045, 'max_depth': 4, 'subsample': 0.93, 'objective': 'reg:linear',
              'eval_metric': 'rmse', 'seed': 42}

LEAKS = {
    1: 71.34112, 12: 109.30903, 23: 115.21953, 28: 92.00675, 42: 87.73572, 43: 129.79876,
    45: 99.55671, 57: 116.02167, 3977: 132.08556, 88: 90.33211, 89: 130.55165, 93: 105.79792,
    94: 103.04672, 1001: 111.65212, 104: 92.37968, 72: 110.54742, 78: 125.28849, 105: 108.5069,
    110: 83.31692, 1004: 91.472, 1008: 106.71967, 1009: 108.21841, 973: 106.76189,
    8002: 95.84858, 8007: 87.44019, 1644: 99.14157, 337: 101.23135, 253: 115.93724,
    8416: 96.84773, 259: 93.33662, 262: 75.35182, 1652: 89.77625,
}


class AuthorLabels(BaseEstimator, TransformerMixin):
    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorLabels":
        self.encoders_ = {
            c: LabelEncoder().fit(list(X[c].values))
            for c in X.columns
            if X[c].dtype == object or pd.api.types.is_string_dtype(X[c])
        }
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = X.copy()
        for c, encoder in self.encoders_.items():
            out[c] = encoder.transform(list(out[c].values))
        return out


class AuthorComponents(BaseEstimator, TransformerMixin):
    """get_additional_features without magic; random_state is added to the author's 420."""

    def __init__(self, with_id: bool = False, n_comp: int = 12, random_state: int = 0) -> None:
        self.with_id = with_id
        self.n_comp = n_comp
        self.random_state = random_state

    def _decompositions(self) -> list[tuple[str, Any]]:
        seed, n = 420 + self.random_state, self.n_comp
        return [
            ("tsvd", TruncatedSVD(n_components=n, random_state=seed)),
            ("pca", PCA(n_components=n, random_state=seed)),
            ("ica", FastICA(n_components=n, random_state=seed)),
            ("grp", GaussianRandomProjection(n_components=n, eps=0.1, random_state=seed)),
            ("srp", SparseRandomProjection(n_components=n, dense_output=True, random_state=seed)),
        ]

    def _cols(self, X: pd.DataFrame) -> list[str]:
        return [c for c in X.columns if self.with_id or c != ID]

    def _assign(self, X: pd.DataFrame, results: dict[str, np.ndarray]) -> pd.DataFrame:
        out = X.copy()
        for i in range(1, self.n_comp + 1):
            for name in results:
                out[f"{name}_{i}"] = results[name][:, i - 1]
        return out

    def fit_transform(self, X: pd.DataFrame, y: Any = None, **params: Any) -> pd.DataFrame:
        self.cols_ = self._cols(X)
        self.fitted_ = []
        results = {}
        for name, decomposition in self._decompositions():
            results[name] = decomposition.fit_transform(X[self.cols_])
            self.fitted_.append((name, decomposition))
        return self._assign(X, results)

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorComponents":
        self.fit_transform(X)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return self._assign(X, {name: d.transform(X[self.cols_]) for name, d in self.fitted_})


class LgbRegressor(RegressorMixin, BaseEstimator):
    """lgb.train with the author's params; random_state is added to his seeds 42."""

    def __init__(self, params: dict[str, Any] | None = None, rounds: int = 800,
                 random_state: int = 0) -> None:
        self.params = params
        self.rounds = rounds
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y: Any) -> "LgbRegressor":
        params = {**(self.params or {}), "num_threads": N_JOBS}
        for key in ("bagging_seed", "feature_fraction_seed"):
            params[key] = params[key] + self.random_state
        self.booster_ = lgb.train(params, lgb.Dataset(X, y), num_boost_round=self.rounds)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.booster_.predict(X)


class XgbRegressor(RegressorMixin, BaseEstimator):
    """xgb.train with base_score the training mean; random_state is added to `seed` if set."""

    def __init__(self, params: dict[str, Any] | None = None, rounds: int = 100,
                 random_state: int = 0) -> None:
        self.params = params
        self.rounds = rounds
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y: Any) -> "XgbRegressor":
        params = {**(self.params or {}), "base_score": float(np.mean(y)), "nthread": N_JOBS}
        if "seed" in params:
            params["seed"] = params["seed"] + self.random_state
        self.booster_ = xgb.train(params, xgb.DMatrix(X, y), num_boost_round=self.rounds)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.booster_.predict(xgb.DMatrix(X))


class StackAndXgb(RegressorMixin, BaseEstimator):
    """l. 228–371: out-of-fold stack of three models under an xgb meta model, averaged with one xgb."""

    def __init__(self, base_models: Any = None, meta: Any = None, single: Any = None,
                 weight: float = 0.75, n_splits: int = 5, random_state: int = 0) -> None:
        self.base_models = base_models
        self.meta = meta
        self.single = single
        self.weight = weight
        self.n_splits = n_splits
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y: Any) -> "StackAndXgb":
        y = pd.Series(np.asarray(y), index=X.index)
        shuffled = X.assign(**{TARGET: y}).sample(frac=1, random_state=420 + self.random_state)
        shuffled = shuffled.reset_index(drop=True)
        features, label = shuffled.drop(columns=[TARGET]), shuffled[TARGET]
        folds = list(KFold(n_splits=self.n_splits, shuffle=False).split(features))
        oof = pd.DataFrame(index=features.index)
        self.base_ = []
        for name, model in self.base_models:
            # A list of models is out of reach of set_params; the run's seed is given here.
            model = clone(model).set_params(**{
                k: self.random_state for k in model.get_params() if k.endswith("random_state")
            })
            column = np.zeros(len(features))
            for fit_idx, out_idx in folds:
                fold_model = clone(model).fit(features.iloc[fit_idx], label.iloc[fit_idx])
                column[out_idx] = fold_model.predict(features.iloc[out_idx])
            oof[name] = column
            self.base_.append((name, clone(model).fit(features, label)))
        self.meta_ = clone(self.meta).fit(oof, label)
        self.single_ = clone(self.single).fit(X, np.asarray(y))
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        level1 = pd.DataFrame({name: model.predict(X) for name, model in self.base_}, index=X.index)
        stacked = self.meta_.predict(level1)
        average = self.weight * self.single_.predict(X) + (1 - self.weight) * stacked
        ids = X[ID].astype(int).to_numpy()
        return np.array([LEAKS.get(i, p) for i, p in zip(ids, average)], dtype=float)


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    gbdt = GradientBoostingRegressor(n_estimators=1000, max_features=0.95, learning_rate=0.005,
                                     max_depth=4, random_state=0)
    base = [("gbdt", gbdt), ("lgb", LgbRegressor(dict(LGB_PARAMS), rounds=800)),
            ("las", Lasso(alpha=5, random_state=42))]
    single = Pipeline([("components", AuthorComponents(with_id=True)),
                       ("xgb", XgbRegressor(dict(XGB_PARAMS), rounds=1250))])
    model = StackAndXgb(base_models=base, meta=XgbRegressor(dict(META_PARAMS), rounds=900),
                        single=single)
    return Pipeline([("encode", AuthorLabels()), ("components", AuthorComponents()),
                     ("model", model)])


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
