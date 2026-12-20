"""CES adapter: Kaggle kernel cast42/gridsearchcv-with-feature-in-xgboost (E70, 31.10.2026).

flavours-of-physics: whether a decay is the signal τ → μμμ. The script's grid search
over XGBoost re-expressed as a scikit-learn Pipeline; the script is not executed. Line
numbers are those of gridsearchcv-with-feature-in-xgboost.py.

  features — flight_dist_sig = FlightDistance / FlightDistanceError (add_features,
             lines 23–26, 33–34), then every column but id, min_ANNmuon, production,
             mass, signal, SPDhits and IP, in the order of the table (lines 44–46).
             mass, production and min_ANNmuon are not in the competition's frame
             (12.10/12): the author drops them all the same.
  model    — GridSearchCV over XGBClassifier (binary:logistic, learning_rate 0.3,
             min_child_weight 3, subsample 0.7, colsample_bytree 0.7, seed 1337), max_depth
             5 or 6 and 50 or 100 trees, ROC AUC on StratifiedKFold(5, shuffle), refitted on
             the whole training part with the best pair (lines 50–67). The values the
             author's grid fixes to one are set on the estimator, which is the same search.

The author's folds are shuffled without a seed (old sklearn.cross_validation drew them
from numpy's unseeded generator), so the original picks its folds anew on every run;
here they take the model seed, so that a repeat with the same seed is identical.
`silent` and `nthread` of the grid are dropped (logging and threads, xgboost 3 has
`verbosity` and n_jobs); xgboost 3 builds trees by `hist`, the author's by `exact` —
version drift (20.10/7). Not carried over: the printout of the best parameters (lines
69–72), the KS, CvM and truncated AUC checks on check_agreement, check_correlation and
the training rows (lines 11, 36–41, 74–96: diagnostics on the organisers' check tables
and evaluation.py, nothing of them reaches the model), the submission file (lines 116–118).

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
ROC AUC, predictions are labels at the training part's class share (20.10/5).
"""

import os
from pathlib import Path
from typing import Any

import pandas as pd
import xgboost as xgb
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "cast42/gridsearchcv-with-feature-in-xgboost"
COMPETITION = "flavours-of-physics"
TASK = "binary"
TARGET = "signal"
METRIC = "roc_auc"
MSS_COLUMNS = ("IPSig", "IP", "dira")  # 20.10/4; the author drops IP
# The booster sits inside the grid search; its settings outside the grid are moved by name (PPS).
MODEL_PARAMS = ("estimator__learning_rate", "estimator__min_child_weight")
SPLIT_SEED = kaggle.SPLIT_SEED
AUTHOR_SEED = 1337

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))
FILTER_OUT = ['id', 'min_ANNmuon', 'production', 'mass', 'signal', 'SPDhits', 'IP']
GRID = {'max_depth': [5, 6], 'n_estimators': [50, 100]}


class AuthorFeatures(BaseEstimator, TransformerMixin):
    """Lines 23–26 and 44–46: the flight distance significance, the author's columns."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorFeatures":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()
        df['flight_dist_sig'] = df['FlightDistance'] / df['FlightDistanceError']
        return df[[f for f in df.columns if f not in FILTER_OUT]]


class SeededGridSearch(GridSearchCV):
    """GridSearchCV whose shuffled folds and booster seed follow one random_state."""

    def __init__(self, estimator: Any, param_grid: Any, *, scoring: Any = None,
                 n_jobs: Any = None, refit: Any = True, cv: Any = None, verbose: int = 0,
                 pre_dispatch: Any = "2*n_jobs", error_score: Any = float("nan"),
                 return_train_score: bool = False, random_state: int = 0) -> None:
        super().__init__(estimator, param_grid, scoring=scoring, n_jobs=n_jobs, refit=refit,
                         cv=cv, verbose=verbose, pre_dispatch=pre_dispatch,
                         error_score=error_score, return_train_score=return_train_score)
        self.random_state = random_state

    def fit(self, X: Any, y: Any = None, **params: Any) -> "SeededGridSearch":
        self.estimator.set_params(random_state=AUTHOR_SEED + self.random_state)
        self.cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=self.random_state)
        return super().fit(X, y, **params)


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    booster = xgb.XGBClassifier(objective='binary:logistic', learning_rate=0.3, min_child_weight=3,
                                subsample=0.7, colsample_bytree=0.7, random_state=AUTHOR_SEED,
                                n_jobs=N_JOBS)
    search = SeededGridSearch(booster, GRID, n_jobs=1, refit=True, scoring='roc_auc')
    return Pipeline([("features", AuthorFeatures()), ("model", search)])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")
              and "estimator" not in k}
    pipeline = pipeline.set_params(**seeded)
    features = frame.drop(columns=[TARGET])
    pipeline.fit(features.loc[~test], frame.loc[~test, TARGET])
    probabilities = pipeline.predict_proba(features.loc[test])[:, 1]
    metric = roc_auc_score(frame.loc[test, TARGET], probabilities)
    labels = kaggle.labels_at_share(probabilities, float(frame.loc[~test, TARGET].mean()))
    return RunResult(float(metric), frame.index[test].to_numpy(), labels)
