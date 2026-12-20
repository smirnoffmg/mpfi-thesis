"""CES adapter: Kaggle kernel omarito/gridsearchcv-xgbregressor-0-556-lb (E70, 05.11.2026).

mercedes-benz-greener-manufacturing: the time a car spends on the test bench. The
author's script re-expressed as a scikit-learn Pipeline; the script itself is not
executed. Line numbers are those of gridsearchcv-xgbregressor-0-556-lb.py.

  clean  — datacleaner.autoclean over the training and test rows together (l. 28–30):
           each column's gaps filled with its median (its mode for text), text columns
           label encoded. Like the author's concatenation it sees every row at once,
           training part first. The target is left out before it (the author drops it
           after, l. 33–35; autoclean treats columns one by one, so the features are
           the same). ID stays a feature, as in the author's X (l. 33).
  model  — the training rows split 75/25 by train_test_split (l. 36); GridSearchCV
           (scikit-learn's default 5 unshuffled folds, R²) over XGBRegressor on the 75 %
           with min_child_weight 4–5, gamma 0.3–0.5, subsample and colsample_bytree
           0.6–1.0, max_depth 2–4: 450 settings (l. 39–46); the refitted best estimator
           predicts the test rows (l. 52).

The author seeds neither the split nor XGBoost: the split takes the run's model seed
(01.11 a), XGBoost's library default seed 0 is replaced by the run's seed. Not carried
over: the R² printed on the 25 % (l. 49) and the submission file (l. 53–56); the
datacleaner version query to PyPI is switched off (ignore_update_check), it changes no
data.

Behaviour on today's libraries (20.10/7), the same as the E71 check gives the original:
text columns are object columns, as pandas read them in 2017 (pandas 3 reads them as
`str`, which autoclean leaves unencoded); autoclean's `fillna(..., inplace=True)` on a
selected column does nothing under pandas 3 Copy-on-Write, so a gap stays a gap (XGBoost
takes it as missing, the label encoder as a label of its own); the competition's
features have no gaps. GridSearchCV has 5 folds (3 in 2017) and XGBRegressor 100 trees
at learning rate 0.3 (0.1 in 2017).

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric R²
(the competition's), predictions are times.
"""

import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from datacleaner import autoclean
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin
from sklearn.metrics import r2_score
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "omarito/gridsearchcv-xgbregressor-0-556-lb"
COMPETITION = "mercedes-benz-greener-manufacturing"
TASK = "regression"
TARGET = "y"
METRIC = "r2"
MSS_COLUMNS = ("X0", "X127", "X314")  # 20.10/4
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))

PARAMS = {'min_child_weight': [4, 5], 'gamma': [i / 10.0 for i in range(3, 6)],
          'subsample': [i / 10.0 for i in range(6, 11)],
          'colsample_bytree': [i / 10.0 for i in range(6, 11)], 'max_depth': [2, 3, 4]}


class AutoClean(BaseEstimator, TransformerMixin):
    def fit(self, X: pd.DataFrame, y: Any = None) -> "AutoClean":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        data = X.astype({c: object for c in X.columns if pd.api.types.is_string_dtype(X[c])})
        return autoclean(data, ignore_update_check=True)


class GridSearchXGB(RegressorMixin, BaseEstimator):
    """l. 36–52: a 75 % split of the rows it is given, a grid search, the best estimator."""

    def __init__(self, random_state: int = 0) -> None:
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y: Any) -> "GridSearchXGB":
        X_fit, X_val, y_fit, y_val = train_test_split(X, y, random_state=self.random_state)
        xgb = XGBRegressor(n_jobs=N_JOBS, random_state=self.random_state)
        self.grid_ = GridSearchCV(xgb, PARAMS)
        self.grid_.fit(X_fit, y_fit)
        self.best_estimator_ = self.grid_.best_estimator_
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return np.asarray(self.best_estimator_.predict(X))


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    return Pipeline([("clean", AutoClean()), ("model", GridSearchXGB())])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    train, held = frame.loc[~test], frame.loc[test]
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    prepare, model = pipeline[:-1], pipeline.steps[-1][1]
    features = prepare.fit_transform(pd.concat([train, held]).drop(columns=[TARGET]))
    model.fit(features.iloc[:len(train)], train[TARGET].to_numpy())
    predicted = model.predict(features.iloc[len(train):])
    return RunResult(float(r2_score(held[TARGET], predicted)), held.index.to_numpy(), predicted)
