"""CES adapter: Kaggle kernel eikedehling/stack-of-svm-elasticnet-xgboost-rf-0-55 (E70, 20.10.2026).

mercedes-benz-greener-manufacturing: the time a car spends on the test bench. The
kernel's script re-expressed as a scikit-learn Pipeline; the script itself is not
executed. Line numbers are those of stack-of-svm-elasticnet-xgboost-rf-0-55.py.

  dummies — one-hot with drop_first over the training and test rows together, ID and
            the target left out (l. 22–26); like the author's concatenation it is fitted
            on every row at once, training part first.
  model   — out-of-fold stacking on 5 shuffled folds (random_state 2016) of four models,
            each fitted on four folds, its test prediction the mean over the five fits
            (l. 101–137): SVR(rbf, C 1, epsilon 0.05) after RobustScaler and PCA, on
            log1p of the target (l. 41–56); ElasticNet(alpha 0.001, l1_ratio 0.1) after
            RobustScaler and PCA(125), on log1p (l. 61–63); XGBRegressor(depth 4, lr
            0.005, subsample 0.921, reg:linear, 1300 trees, base_score the training
            mean) on the features plus 10 PCA and 10 FastICA columns (l. 68–75);
            RandomForestRegressor(250 trees, min_samples_split 25, min_samples_leaf 25,
            depth 3) (l. 85–86); then ElasticNet(l1_ratio 0.1, alpha 1.4) on the four
            out-of-fold columns (l. 139–142).

The author sets no seed for the forest, PCA, FastICA or XGBoost, so his own runs differ;
here the run's model seed is given to each. Today's PCA and FastICA take no y in
transform, so AddColumns calls transform(X), as the E71 check does with the original
(20.10/7).

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric R²
(the competition's), predictions are times.
"""

import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin, clone
from sklearn.decomposition import PCA, FastICA
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import ElasticNet
from sklearn.metrics import r2_score
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline, _name_estimators
from sklearn.preprocessing import RobustScaler
from sklearn.svm import SVR

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "eikedehling/stack-of-svm-elasticnet-xgboost-rf-0-55"
COMPETITION = "mercedes-benz-greener-manufacturing"
TASK = "regression"
TARGET = "y"
METRIC = "r2"
MSS_COLUMNS = ("X0", "X127", "X314")  # 20.10/4
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))


class AuthorDummies(BaseEstimator, TransformerMixin):
    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorDummies":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return pd.get_dummies(X.drop(columns=["ID"], errors="ignore"), drop_first=True)


class AddColumns(BaseEstimator, TransformerMixin):
    # The author's parameter is `transform_`; a trailing underscore breaks scikit-learn's
    # nested parameter names (transform___random_state), so it is called `transformer`.
    def __init__(self, transformer: Any = None) -> None:
        self.transformer = transformer

    def fit(self, X: Any, y: Any = None) -> "AddColumns":
        self.transformer.fit(X, y)
        return self

    def transform(self, X: Any, y: Any = None) -> np.ndarray:
        xform_data = self.transformer.transform(X)
        return np.append(X, xform_data, axis=1)


class LogExpPipeline(Pipeline):
    def fit(self, X: Any, y: Any, **params: Any) -> None:  # type: ignore[override]
        super().fit(X, np.log1p(y))

    def predict(self, X: Any, **params: Any) -> np.ndarray:
        return np.expm1(super().predict(X))


class Stack(RegressorMixin, BaseEstimator):
    """The author's Ensemble.fit_predict split into fit and predict."""

    def __init__(
        self, base_models: Any = None, stacker: Any = None, n_splits: int = 5, random_state: int = 0
    ) -> None:
        self.base_models = base_models
        self.stacker = stacker
        self.n_splits = n_splits
        self.random_state = random_state

    def _prepared(self, clf: Any, y_mean: float) -> Any:
        """The run's seed for every random part; XGBoost starts from the training mean (l. 68)."""
        params = clone(clf).get_params(deep=True)
        settings = {k: self.random_state for k in params if k.endswith("random_state")}
        settings.update({k: y_mean for k in params if k.endswith("base_score")})
        return clone(clf).set_params(**settings)

    def fit(self, X: Any, y: Any) -> "Stack":
        X, y = np.array(X), np.array(y)
        folds = list(KFold(n_splits=self.n_splits, shuffle=True, random_state=2016).split(X, y))
        S_train = np.zeros((X.shape[0], len(self.base_models)))
        self.fitted_ = []
        for i, clf in enumerate(self.base_models):
            prepared = self._prepared(clf, float(np.mean(y)))
            per_fold = []
            for train_idx, test_idx in folds:
                model = clone(prepared)
                model.fit(X[train_idx], y[train_idx])
                S_train[test_idx, i] = model.predict(X[test_idx])[:]
                per_fold.append(model)
            self.fitted_.append(per_fold)
        self.stacker_ = clone(self.stacker).fit(S_train, y)
        return self

    def predict(self, X: Any) -> np.ndarray:
        T = np.array(X)
        S_test = np.column_stack(
            [np.mean([m.predict(T)[:] for m in per_fold], axis=0) for per_fold in self.fitted_]
        )
        return np.asarray(self.stacker_.predict(S_test)[:])


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    svm_pipe = LogExpPipeline(_name_estimators([RobustScaler(), PCA(random_state=0),
                                                SVR(kernel='rbf', C=1.0, epsilon=0.05)]))
    en_pipe = LogExpPipeline(_name_estimators([RobustScaler(), PCA(n_components=125, random_state=0),
                                               ElasticNet(alpha=0.001, l1_ratio=0.1)]))
    xgb_model = xgb.XGBRegressor(max_depth=4, learning_rate=0.005, subsample=0.921,
                                 objective='reg:linear', n_estimators=1300, random_state=0,
                                 n_jobs=N_JOBS)
    xgb_pipe = Pipeline(_name_estimators([AddColumns(transformer=PCA(n_components=10, random_state=0)),
                                          AddColumns(transformer=FastICA(n_components=10, max_iter=500,
                                                                        random_state=0)),
                                          xgb_model]))
    rf_model = RandomForestRegressor(n_estimators=250, n_jobs=N_JOBS, min_samples_split=25,
                                     min_samples_leaf=25, max_depth=3, random_state=0)
    stack = Stack(base_models=(svm_pipe, en_pipe, xgb_pipe, rf_model),
                  stacker=ElasticNet(l1_ratio=0.1, alpha=1.4), n_splits=5)
    return Pipeline([("dummies", AuthorDummies()), ("model", stack)])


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
