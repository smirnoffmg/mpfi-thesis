"""CES adapter: Kaggle kernel tilii7/hyperparameter-grid-search-with-xgboost (E70).

porto-seguro-safe-driver-prediction: whether a driver files an insurance claim next
year, scored by normalized Gini. The notebook's randomized hyperparameter search over
XGBoost re-expressed as a scikit-learn Pipeline; the notebook is not executed. Cell
numbers are those of hyperparameter-grid-search-with-xgboost.ipynb.

  drop    — `id` (and the target) dropped from the features (cell 3); every other column
            of train.csv goes to the model as read, -1 gaps included.
  model   — RandomizedSearchCV (cell 9): 5 combinations drawn from the grid of cell 5
            (min_child_weight 1/5/10, gamma 0.5/1/1.5/2/5, subsample 0.6/0.8/1.0,
            colsample_bytree 0.6/0.8/1.0, max_depth 3/4/5), scored by ROC AUC on 3
            stratified shuffled folds (random_state 1001), 4 parallel jobs, refit on the
            whole training part; the estimator is XGBClassifier(learning_rate 0.02,
            600 trees, binary:logistic, silent, nthread 1) of cell 7. The search runs
            inside fit, as the author's random_search.fit(X, Y) does (a search over a
            fixed model, not AutoML: 02.11 g). The submission is predict_proba[:, 1] of
            the refitted best estimator (cell 13).

Seeds: the search's random_state (1001 in the author's run) and the booster's seed
(xgboost's default 0 in the author's run) take the run's model seed; the fold seed 1001
stays fixed.

Not carried over: the timer (cell 3), printing and saving cv_results_ (cell 11), the
submission file (cell 13), the brute-force GridSearchCV that the author left commented
out (cell 15).

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
normalized Gini of the probabilities; predictions are labels at the training part's
class share (20.10/5).

Data: the competition's training frame as check-data built it (E65), cached as
<data_dir>/frame.parquet on first load.
"""

import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "tilii7/hyperparameter-grid-search-with-xgboost"
COMPETITION = "porto-seguro-safe-driver-prediction"
TASK = "binary"
TARGET = "target"
METRIC = "normalized_gini"
MSS_COLUMNS = ("ps_car_11_cat", "ps_calc_02", "ps_car_12")  # 20.10/4
# The searched settings are drawn inside fit; the fixed ones of cell 7 can be moved.
MODEL_PARAMS = ("model__estimator__learning_rate", "model__estimator__n_estimators")
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))

PARAMS = {
    'min_child_weight': [1, 5, 10],
    'gamma': [0.5, 1, 1.5, 2, 5],
    'subsample': [0.6, 0.8, 1.0],
    'colsample_bytree': [0.6, 0.8, 1.0],
    'max_depth': [3, 4, 5],
}
FOLDS = 3
PARAM_COMB = 5
FOLD_SEED = 1001


class DropColumns(BaseEstimator, TransformerMixin):
    def __init__(self, columns: tuple[str, ...] = ("id",)) -> None:
        self.columns = columns

    def fit(self, X: pd.DataFrame, y: Any = None) -> "DropColumns":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return X.drop(columns=list(self.columns))


def build_pipeline() -> Pipeline:
    xgb = XGBClassifier(learning_rate=0.02, n_estimators=600, objective='binary:logistic',
                        silent=True, nthread=1, random_state=0)
    search = RandomizedSearchCV(
        xgb, param_distributions=PARAMS, n_iter=PARAM_COMB, scoring='roc_auc', n_jobs=N_JOBS,
        cv=StratifiedKFold(n_splits=FOLDS, shuffle=True, random_state=FOLD_SEED),
        random_state=1001,
    )
    return Pipeline([("drop", DropColumns()), ("model", search)])


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def _gini(y: np.ndarray, p: np.ndarray) -> float:
    rows = np.asarray(np.c_[y, p, np.arange(len(y))], dtype=float)
    rows = rows[np.lexsort((rows[:, 2], -rows[:, 1]))]
    return float((rows[:, 0].cumsum().sum() / rows[:, 0].sum() - (len(y) + 1) / 2) / len(y))


def normalized_gini(y: np.ndarray, p: np.ndarray) -> float:
    return _gini(y, p) / _gini(y, y)


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    pipeline = pipeline.set_params(model__random_state=model_seed,
                                   model__estimator__random_state=model_seed)
    features = frame.drop(columns=[TARGET])
    pipeline.fit(features.loc[~test], frame.loc[~test, TARGET].to_numpy())
    probabilities = pipeline.predict_proba(features.loc[test])[:, 1]
    metric = normalized_gini(frame.loc[test, TARGET].to_numpy(), probabilities)
    labels = kaggle.labels_at_share(probabilities, float(frame.loc[~test, TARGET].mean()))
    return RunResult(float(metric), frame.index[test].to_numpy(), labels)
