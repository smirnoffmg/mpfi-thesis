"""CES adapter: Kaggle kernel sggpls/santander-pipeline-kernel-xgb-fe-lb1-38 (E70, 05.11.2026).

santander-value-prediction-challenge: the value of a customer's transaction (regression on
4991 anonymous columns, scored by RMSLE). The author's script is already a scikit-learn
Pipeline; its classes are carried over as written (line numbers are those of
original/santander-pipeline-kernel-xgb-fe-lb1-38.py), with the compatibility changes the
E71 run of the original needed (original-env/patches.md).

  frame  — train.csv without ID and target (get_input, lines 338–345); the target is
           log1p(target) (line 341), the prediction expm1 of the model's (line 406).
  vt     — VarianceThreshold(0.0): constant columns dropped (line 375).
  ut     — UniqueTransformer: duplicate columns dropped; np.unique(axis=1) also sorts the
           kept columns by their values (lines 95–110, 376).
  fu     — FeatureUnion (lines 377–386) of
           pca      PCA(100) (line 379); the author sets no seed and the randomized solver
                    is chosen for this shape, so it takes the run's seed (01.11 a);
           ct-2/3/5/auto  ClassifierTransformer (lines 140–197): the log target binned into
                    2, 3, 5 and 'auto' histogram bins (BinningTransformer, lines 27–92, with
                    the author's off-by-one in _digitize kept), a RandomForestClassifier
                    (get_rfc, lines 326–335: 100 trees, max_features 0.5, 270 leaves,
                    min_impurity_decrease 1e-4, random_state 123) fitted on each of 5
                    unshuffled stratified folds; transform predicts, on whatever rows it is
                    given, fold by fold of an unshuffled KFold(5) over those rows — so on the
                    training rows the folds do not match the ones fitted (fit_transform has no
                    y), and each holdout row is scored by the forest of its position's fold;
                    kept as written;
           st       StatsTransformer (lines 113–137, 287–323): per row, 25 statistics of the
                    nonzero values, their first and second differences and the same over the
                    unique values (150 columns); the percentiles are of q = 0.05…0.95
                    percent, as typed.
  xgb-cv — XGBRegressorCV (lines 211–284, 388–393): XGBRegressor (1000 trees, lr 0.02,
           depth 22, min_child_weight 57, gamma 1.45, alpha 0, lambda 0, subsample 0.67,
           colsample_bytree 0.054, colsample_bylevel 0.5, random_state 456; lines
           350–365) on each of 10 unshuffled folds, early stopping after 15 rounds on the
           fold's RMSE; the prediction is the mean of the 10 boosters.

Seeds: the run's model seed s gives the forests random_state 123 + s, the boosters 456 + s and
PCA s, so s = 0 is the author's run (with PCA seeded 0 under 01.11 a). Folds are unshuffled.

Today's libraries (20.10/7), the same in the E71 original: joblib imported directly
(sklearn.externals.joblib is gone), check_array's force_all_finite renamed ensure_all_finite,
early_stopping_rounds and eval_metric passed to the XGBRegressor constructor (xgboost 2+;
'reg:linear' still runs, as a deprecated alias of reg:squarederror). n_jobs -1 → CES_N_JOBS (forests, booster,
statistics). The booster predicts at its best iteration (today's behaviour).
The module registers itself with cloudpickle by value: StatsTransformer sends its bound
method to loky worker processes, which cannot import a module loaded from a file path.

Not carried over: the printed CV scores (lines 400–403) and the submission file (408–411).

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric RMSLE
(the competition's), predictions are the transaction values.
"""

import collections.abc
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xgboost as xgb
from joblib import Parallel, delayed
import cloudpickle
from scipy.stats import kurtosis, skew
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin, clone, is_classifier
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import VarianceThreshold
from sklearn.metrics import mean_squared_log_error
from sklearn.model_selection._split import check_cv
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.utils import check_array
from sklearn.utils.validation import _num_samples, check_is_fitted

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "sggpls/santander-pipeline-kernel-xgb-fe-lb1-38"
COMPETITION = "santander-value-prediction-challenge"
TASK = "regression"
TARGET = "target"
METRIC = "rmsle"
MSS_COLUMNS = ("f190486d6", "024c577b9", "5c6487af1")  # 20.10/4
SPLIT_SEED = kaggle.SPLIT_SEED

# StatsTransformer sends its bound method to loky worker processes; this module is loaded
# from a file path (ces_runner.adapter.load), so workers cannot import it by name.
cloudpickle.register_pickle_by_value(sys.modules[__name__])

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))
RFC_SEED = 123
XGB_SEED = 456


def _bins_iterator(bins: Any, n_features: int) -> Any:
    if isinstance(bins, (int, str)):
        for _ in range(n_features):
            yield bins
    elif isinstance(bins, collections.abc.Iterable):
        yield from bins


def _digitize(arr: np.ndarray, bin_edges: np.ndarray) -> np.ndarray:
    bins = len(bin_edges) - 1
    arr = np.digitize(arr, bin_edges)
    arr[arr == 0] = 1
    arr[arr == bins - 1] = bins
    arr -= 1
    return arr


def _bin_edges(arr: np.ndarray, bins: Any) -> np.ndarray:
    return np.histogram_bin_edges(a=arr, bins=bins)


class BinningTransformer(BaseEstimator, TransformerMixin):
    def __init__(self, bins: Any = 'auto', n_jobs: int = -1, verbose: bool = False,
                 pre_dispatch: str = '2*n_jobs') -> None:
        self.bins = bins
        self.n_jobs = n_jobs
        self.verbose = verbose
        self.pre_dispatch = pre_dispatch

    def fit(self, X: Any, y: Any = None) -> "BinningTransformer":
        X = check_array(X, accept_sparse=False, ensure_all_finite=True, dtype='numeric',
                        estimator=self)
        n_features = X.shape[1]
        bins_iter = _bins_iterator(self.bins, n_features)
        parallel = Parallel(n_jobs=self.n_jobs, pre_dispatch=self.pre_dispatch,
                            verbose=self.verbose)
        self.bin_edges_ = parallel(delayed(_bin_edges)(X[:, i], bins)
                                   for i, bins in enumerate(bins_iter))
        return self

    def transform(self, X: Any, y: Any = None) -> np.ndarray:
        check_is_fitted(self, 'bin_edges_')
        X = check_array(X, accept_sparse=False, ensure_all_finite=True, dtype='numeric',
                        estimator=self)
        parallel = Parallel(n_jobs=self.n_jobs, pre_dispatch=self.pre_dispatch,
                            verbose=self.verbose)
        return np.array(parallel(delayed(_digitize)(X[:, i], bin_edges)
                                 for i, bin_edges in enumerate(self.bin_edges_))).T


class UniqueTransformer(BaseEstimator, TransformerMixin):
    def __init__(self, axis: int = 1, accept_sparse: bool = False) -> None:
        if axis == 0:
            raise NotImplementedError('axis is 0! Not implemented!')
        if accept_sparse:
            raise NotImplementedError('accept_sparse is True! Not implemented!')
        self.axis = axis
        self.accept_sparse = accept_sparse

    def fit(self, X: Any, y: Any = None) -> "UniqueTransformer":
        _, self.unique_indices_ = np.unique(X, axis=self.axis, return_index=True)
        return self

    def transform(self, X: Any, y: Any = None) -> Any:
        return X[:, self.unique_indices_]


class StatsTransformer(BaseEstimator, TransformerMixin):
    def __init__(self, stat_funs: Any = None, n_jobs: int = -1, verbose: int = 0,
                 pre_dispatch: str = '2*n_jobs') -> None:
        self.stat_funs = stat_funs
        self.n_jobs = n_jobs
        self.verbose = verbose
        self.pre_dispatch = pre_dispatch

    def _get_stats(self, row: np.ndarray) -> list[Any]:
        return [fun(row) for fun in self.stat_funs]

    def fit(self, X: Any, y: Any = None) -> "StatsTransformer":
        return self

    def transform(self, X: Any, y: Any = None) -> np.ndarray:
        n_samples = _num_samples(X)
        parallel = Parallel(n_jobs=self.n_jobs, verbose=self.verbose,
                            pre_dispatch=self.pre_dispatch)
        stats_list = parallel(delayed(self._get_stats)(X[i, :]) for i in range(n_samples))
        return np.array(stats_list)


class BaseEstimatorTransformer(BaseEstimator, TransformerMixin):
    def __init__(self, estimator: Any = None, cv: Any = 3) -> None:
        self.estimator = estimator
        self.cv = cv

    def _get_labels(self, y: Any) -> Any:
        return y

    def fit(self, X: Any, y: Any) -> "BaseEstimatorTransformer":
        y = self._get_labels(y)
        cv = check_cv(self.cv, y, classifier=is_classifier(self.estimator))
        self.estimators_ = []
        for train, _ in cv.split(X, y):
            self.estimators_.append(clone(self.estimator).fit(X[train], y[train]))
        return self

    def _transform(self, X: Any, y: Any = None, method: Any = None,
                   X_transform: Any = None) -> Any:
        cv = check_cv(self.cv, y, classifier=is_classifier(self.estimator))
        for estimator, (_, test) in zip(self.estimators_, cv.split(X, y)):
            X_transform[test] = getattr(estimator, method)(X[test])
        return X_transform

    def transform(self, X: Any, y: Any = None) -> np.ndarray:
        X_transform = np.zeros(X.shape[0])
        X_transform = self._transform(X=X, y=y, method='predict', X_transform=X_transform)
        return np.array([X_transform]).T


class ClassifierTransformer(BaseEstimatorTransformer):
    def __init__(self, estimator: Any = None, n_classes: Any = None, cv: Any = 3) -> None:
        super().__init__(estimator=estimator, cv=cv)
        self.n_classes = n_classes

    @property
    def n_classes_(self) -> int:
        return len(self.estimators_[-1].classes_)

    def _get_labels(self, y: Any) -> Any:
        if self.n_classes is None:
            return super()._get_labels(y)
        bt = BinningTransformer(bins=self.n_classes, n_jobs=1)
        return bt.fit_transform(np.array([y]).T).ravel()

    def transform(self, X: Any, y: Any = None) -> np.ndarray:
        X_prob = np.zeros((X.shape[0], self.n_classes_))
        X_pred = super().transform(X=X, y=y)
        X_prob = self._transform(X=X, y=y, method='predict_proba', X_transform=X_prob)
        return np.hstack([X_prob, X_pred])


class XGBRegressorCV(BaseEstimator, RegressorMixin):
    """Lines 211–284; `random_state` (added for CES) replaces xgb_params' seed when set."""

    def __init__(self, xgb_params: Any = None, fit_params: Any = None, cv: Any = 3,
                 random_state: int | None = None) -> None:
        self.xgb_params = xgb_params
        self.fit_params = fit_params
        self.cv = cv
        self.random_state = random_state

    @property
    def best_scores_(self) -> np.ndarray:
        return np.array([estimator.best_score for estimator in self.estimators_])

    @property
    def cv_score_(self) -> float:
        return float(np.mean(self.best_scores_))

    def fit(self, X: Any, y: Any, **fit_params: Any) -> "XGBRegressorCV":
        cv = check_cv(self.cv, y, classifier=False)
        self.estimators_ = []
        params = dict(self.xgb_params or {})
        if self.random_state is not None:
            params['random_state'] = self.random_state
        fit_rest = dict(self.fit_params or {})
        constructor = {k: fit_rest.pop(k) for k in ('early_stopping_rounds', 'eval_metric')
                       if k in fit_rest}
        for train, valid in cv.split(X, y):
            self.estimators_.append(
                xgb.XGBRegressor(**params, **constructor).fit(
                    X[train], y[train], eval_set=[(X[valid], y[valid])], **fit_rest
                )
            )
        return self

    def predict(self, X: Any) -> np.ndarray:
        y_pred = [estimator.predict(X) for estimator in self.estimators_]
        return np.mean(y_pred, axis=0)


class _StatFunAdaptor:
    def __init__(self, stat_fun: Any, *funs: Any, **stat_fun_kwargs: Any) -> None:
        self.stat_fun = stat_fun
        self.funs = funs
        self.stat_fun_kwargs = stat_fun_kwargs

    def __call__(self, x: np.ndarray) -> Any:
        x = x[x != 0]
        for fun in self.funs:
            x = fun(x)
        if x.size == 0:
            return -99999
        return self.stat_fun(x, **self.stat_fun_kwargs)


def diff2(x: np.ndarray) -> np.ndarray:
    return np.diff(x, n=2)


def get_stat_funs() -> list[_StatFunAdaptor]:
    stat_funs = []
    stats = [len, np.min, np.max, np.std, skew, kurtosis] + 19 * [np.percentile]
    stats_kwargs: list[dict[str, Any]] = [{} for _ in range(6)] + [
        {'q': i} for i in np.linspace(0.05, 0.95, 19)]
    for stat, stat_kwargs in zip(stats, stats_kwargs):
        stat_funs.append(_StatFunAdaptor(stat, **stat_kwargs))
        stat_funs.append(_StatFunAdaptor(stat, np.diff, **stat_kwargs))
        stat_funs.append(_StatFunAdaptor(stat, diff2, **stat_kwargs))
        stat_funs.append(_StatFunAdaptor(stat, np.unique, **stat_kwargs))
        stat_funs.append(_StatFunAdaptor(stat, np.unique, np.diff, **stat_kwargs))
        stat_funs.append(_StatFunAdaptor(stat, np.unique, diff2, **stat_kwargs))
    return stat_funs


def get_rfc() -> RandomForestClassifier:
    return RandomForestClassifier(n_estimators=100, max_features=0.5, max_depth=None,
                                  max_leaf_nodes=270, min_impurity_decrease=0.0001,
                                  random_state=RFC_SEED, n_jobs=N_JOBS)


XGB_PARAMS = {
    'n_estimators': 1000, 'objective': 'reg:linear', 'booster': 'gbtree',
    'learning_rate': 0.02, 'max_depth': 22, 'min_child_weight': 57, 'gamma': 1.45,
    'alpha': 0.0, 'lambda': 0.0, 'subsample': 0.67, 'colsample_bytree': 0.054,
    'colsample_bylevel': 0.50, 'n_jobs': N_JOBS, 'random_state': XGB_SEED,
}
FIT_PARAMS = {'early_stopping_rounds': 15, 'eval_metric': 'rmse', 'verbose': False}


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
        ('vt', VarianceThreshold(threshold=0.0)),
        ('ut', UniqueTransformer()),
        ('fu', FeatureUnion([
            ('pca', PCA(n_components=100)),
            ('ct-2', ClassifierTransformer(get_rfc(), n_classes=2, cv=5)),
            ('ct-3', ClassifierTransformer(get_rfc(), n_classes=3, cv=5)),
            ('ct-5', ClassifierTransformer(get_rfc(), n_classes=5, cv=5)),
            ('ct-auto', ClassifierTransformer(get_rfc(), n_classes='auto', cv=5)),
            ('st', StatsTransformer(stat_funs=get_stat_funs(), n_jobs=N_JOBS)),
        ])),
        ('xgb-cv', XGBRegressorCV(xgb_params=dict(XGB_PARAMS), fit_params=dict(FIT_PARAMS),
                                  cv=10)),
    ])


def _seeds(pipeline: Pipeline, model_seed: int) -> dict[str, int]:
    seeds = {}
    for key in pipeline.get_params():
        if key.endswith("estimator__random_state"):
            seeds[key] = RFC_SEED + model_seed
        elif key.endswith("xgb-cv__random_state"):
            seeds[key] = XGB_SEED + model_seed
        elif key.endswith("random_state"):
            seeds[key] = model_seed
    return seeds


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    train, held = frame.loc[~test], frame.loc[test]
    pipeline = pipeline.set_params(**_seeds(pipeline, model_seed))
    pipeline.fit(train.drop(columns=["ID", TARGET]), np.log1p(train[TARGET]).to_numpy())
    predicted = np.expm1(pipeline.predict(held.drop(columns=["ID", TARGET])))
    metric = float(np.sqrt(mean_squared_log_error(held[TARGET], np.clip(predicted, 0, None))))
    return RunResult(metric, held.index.to_numpy(), predicted)
