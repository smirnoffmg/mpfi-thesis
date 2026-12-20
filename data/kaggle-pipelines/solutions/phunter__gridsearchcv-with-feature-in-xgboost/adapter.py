"""CES adapter: Kaggle kernel phunter/gridsearchcv-with-feature-in-xgboost (E70, 03.11.2026).

flavours-of-physics: whether a decay is the signal τ → μμμ. The script's grid search
over XGBoost re-expressed as a scikit-learn Pipeline; the script is not executed. Line
numbers are those of gridsearchcv-with-feature-in-xgboost.py.

  features — add_features (lines 26–40, 47–48): flight_dist_sig, NEW_FD_SUMP, NEW5_lt,
             p_track_Chi2Dof_MAX, p0p2_ip_ratio, p1p2_ip_ratio, DCA_MAX, iso_bdt_min,
             iso_min; then every column but those of filter_out (id, min_ANNmuon,
             production, mass, signal, SPDhits, p0_track_Chi2Dof, CDF1–3, isolationb,
             isolationc, p*_pt, p*_p, p*_eta, DOCAone–three), in the order of the table,
             new columns last (lines 58–59).
  model    — GridSearchCV over XGBClassifier (binary:logistic, learning_rate 0.15,
             max_depth 8, subsample 0.9, colsample_bytree 0.5, 300 trees, seed 1337),
             min_child_weight 3 or 11, refitted on the whole training part with the better
             one (lines 64–76, 84–89). The values the author's grid fixes to one are set on the
             estimator, which is the same search. The score of the search is the
             organisers' truncated weighted ROC AUC, roc_auc_truncated of evaluation.py
             (line 15, lines 79–82), copied below from the organisers' repository
             (yandexdataschool/flavours-of-physics-start, evaluation.py), the file the
             kernel read from ../input.
  folds    — StratifiedKFold(train_eval['signal'], n_folds=5, shuffle=True) (lines 55, 85):
             five stratified folds over the training rows with min_ANNmuon > 0.4, given to
             the search as positions and therefore applied to the first len(train_eval)
             rows of the whole training table, which the search is fitted on (line 89).
             The author's slip is kept: the folds are built here the same way and used as
             positions in the training part. min_ANNmuon is a column of the training table
             only (12.10/12): it is joined back to the frame by id from training.csv, is no
             feature of the model, and on the holdout nothing reads it — it only picks the
             rows the folds are stratified on, a row filter of the training part (02.11 c).

The author's folds are shuffled without a seed (old sklearn.cross_validation drew them
from numpy's unseeded generator); here they take the model seed (01.11 a), and the
booster's seed is 1337 + model seed, so seed 0 is the author's booster. Version drift
(20.10/7): `silent` and `nthread` of the grid are dropped (logging and threads; xgboost 3
has `verbosity`, threads come from CES_N_JOBS); xgboost 3 builds trees by `hist`, the
author's by `exact`; the old grid search averaged fold scores weighted by fold size
(iid=True), the current one does not; `auc(..., reorder=True)` of evaluation.py is
`auc(...)` (the parameter is gone, roc_curve's fpr is already sorted).

Not carried over: the printout of the best parameters (lines 91–94), the KS, CvM and
truncated AUC checks on check_agreement, check_correlation and train_eval (lines 50–54,
96–115: diagnostics on the organisers' check tables, nothing of them reaches the model),
the submission file (lines 118–119).

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
ROC AUC, predictions are labels at the training part's class share (20.10/5).

Data: the competition's training frame as check-data built it (E65) plus `min_ANNmuon`,
cached as <data_dir>/frame.parquet on first load.
"""

import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.metrics import auc, roc_auc_score, roc_curve
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "phunter/gridsearchcv-with-feature-in-xgboost"
COMPETITION = "flavours-of-physics"
TASK = "binary"
TARGET = "signal"
METRIC = "roc_auc"
MSS_COLUMNS = ("IPSig", "IP", "dira")  # 20.10/4
# The booster sits inside the grid search; its settings outside the grid are moved by name (PPS).
MODEL_PARAMS = ("estimator__learning_rate", "estimator__subsample")
SPLIT_SEED = kaggle.SPLIT_SEED
AUTHOR_SEED = 1337
EVAL = "min_ANNmuon"

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))
FILTER_OUT = ['id', 'min_ANNmuon', 'production', 'mass', 'signal', 'SPDhits', 'p0_track_Chi2Dof',
              'CDF1', 'CDF2', 'CDF3', 'isolationb', 'isolationc', 'p0_pt', 'p1_pt', 'p2_pt',
              'p0_p', 'p1_p', 'p2_p', 'p0_eta', 'p1_eta', 'p2_eta', 'DOCAone', 'DOCAtwo',
              'DOCAthree']
GRID = {'min_child_weight': [3, 11]}


def _add_features(df: pd.DataFrame) -> pd.DataFrame:
    df['flight_dist_sig'] = df['FlightDistance'] / df['FlightDistanceError']
    df['NEW_FD_SUMP'] = df['FlightDistance'] / (df['p0_p'] + df['p1_p'] + df['p2_p'])
    df['NEW5_lt'] = df['LifeTime'] * (df['p0_IP'] + df['p1_IP'] + df['p2_IP']) / 3
    df['p_track_Chi2Dof_MAX'] = df.loc[:, ['p0_track_Chi2Dof', 'p1_track_Chi2Dof', 'p2_track_Chi2Dof']].max(axis=1)
    df['p0p2_ip_ratio'] = df['IP'] / df['IP_p0p2']
    df['p1p2_ip_ratio'] = df['IP'] / df['IP_p1p2']
    df['DCA_MAX'] = df.loc[:, ['DOCAone', 'DOCAtwo', 'DOCAthree']].max(axis=1)
    df['iso_bdt_min'] = df.loc[:, ['p0_IsoBDT', 'p1_IsoBDT', 'p2_IsoBDT']].min(axis=1)
    df['iso_min'] = df.loc[:, ['isolationa', 'isolationb', 'isolationc', 'isolationd', 'isolatione', 'isolationf']].min(axis=1)
    return df


def roc_auc_truncated(labels: Any, predictions: Any, tpr_thresholds: Any = (0.2, 0.4, 0.6, 0.8),
                      roc_weights: Any = (4, 3, 2, 1, 0)) -> float:
    """evaluation.py of the organisers: ROC AUC weighted by segments of the true positive rate."""
    assert np.all(predictions >= 0.) and np.all(predictions <= 1.)
    fpr, tpr, _ = roc_curve(labels, predictions)
    area = 0.
    tpr_thresholds = [0.] + list(tpr_thresholds) + [1.]
    for index in range(1, len(tpr_thresholds)):
        tpr_cut = np.minimum(tpr, tpr_thresholds[index])
        tpr_previous = np.minimum(tpr, tpr_thresholds[index - 1])
        area += roc_weights[index - 1] * (auc(fpr, tpr_cut) - auc(fpr, tpr_previous))
    thresholds = np.array(tpr_thresholds)
    area /= np.sum((thresholds[1:] - thresholds[:-1]) * np.array(roc_weights))
    return float(area)


def _score_func(estimator: Any, X: Any, y: Any) -> float:
    """Lines 79–82."""
    pred_probs = estimator.predict_proba(X)[:, 1]
    return roc_auc_truncated(y, pred_probs)


class AuthorFeatures(BaseEstimator, TransformerMixin):
    """Lines 26–40, 58–59: nine new columns, the author's selection, min_ANNmuon kept for the folds."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorFeatures":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = _add_features(X.copy())
        features = [f for f in df.columns if f not in FILTER_OUT]
        return df[features + ([EVAL] if EVAL in df.columns else [])]


class AuthorGridSearch(GridSearchCV):
    """Lines 55, 84–89: folds stratified on the min_ANNmuon > 0.4 rows, used as positions."""

    def __init__(self, estimator: Any, param_grid: Any, *, scoring: Any = None,
                 n_jobs: Any = None, refit: Any = True, cv: Any = None, verbose: int = 0,
                 pre_dispatch: Any = "2*n_jobs", error_score: Any = float("nan"),
                 return_train_score: bool = False, random_state: int = 0) -> None:
        super().__init__(estimator, param_grid, scoring=scoring, n_jobs=n_jobs, refit=refit,
                         cv=cv, verbose=verbose, pre_dispatch=pre_dispatch,
                         error_score=error_score, return_train_score=return_train_score)
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y: Any = None, **params: Any) -> "AuthorGridSearch":
        y = pd.Series(np.asarray(y))
        eval_y = y[(X[EVAL] > 0.4).to_numpy()]
        folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=self.random_state)
        self.cv = list(folds.split(np.zeros(len(eval_y)), eval_y))
        self.estimator.set_params(random_state=AUTHOR_SEED + self.random_state)
        return super().fit(X.drop(columns=[EVAL]), y, **params)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return super().predict_proba(X.drop(columns=[EVAL], errors="ignore"))

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return super().predict(X.drop(columns=[EVAL], errors="ignore"))


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    raw = Path(kaggle.frame_cli.DATA_DIR) / COMPETITION / "data" / "training.csv.zip"
    muon = pd.read_csv(raw, usecols=["id", EVAL]).set_index("id")[EVAL]
    frame[EVAL] = frame["id"].map(muon)
    if frame[EVAL].isna().any():
        raise ValueError("min_ANNmuon missing for some ids")
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    booster = xgb.XGBClassifier(objective='binary:logistic', learning_rate=0.15, max_depth=8,
                                subsample=0.9, colsample_bytree=0.5, n_estimators=300,
                                random_state=AUTHOR_SEED, n_jobs=N_JOBS)
    search = AuthorGridSearch(booster, GRID, n_jobs=1, refit=True, scoring=_score_func)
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
