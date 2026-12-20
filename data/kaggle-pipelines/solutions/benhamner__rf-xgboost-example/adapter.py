"""CES adapter: Kaggle kernel benhamner/rf-xgboost-example (E70, 01.11.2026).

flavours-of-physics: whether a decay is the signal τ → μμμ. The script's blend of a
random forest and XGBoost re-expressed as a scikit-learn Pipeline; the script is not
executed. Line numbers are those of rf-xgboost-example.py.

  features — every column of training.csv but id and its last five, SPDhits,
             production, signal, mass and min_ANNmuon (`train.columns[1:-5]`, lines 10–11),
             in the order of the table. production, mass and min_ANNmuon are not in
             the competition's frame (12.10/12), so the columns are picked by name: the
             same 45 columns the author's slice gives on the full training.csv.
  model    — the mean of two probabilities (lines 29–31): RandomForestClassifier (100
             trees, random_state 1; lines 13–15) and xgb.train with binary:logistic,
             eta 0.3, max_depth 5, min_child_weight 3, subsample 0.7,
             colsample_bytree 0.7, seed 1, 250 rounds (lines 17–27). Here a soft
             VotingClassifier of RandomForestClassifier and XGBClassifier with the same
             settings, which averages the two predict_proba with equal weight.

The model seed is set on both models at once; seed 1 is the author's. `silent` is
dropped (logging only; xgboost 3 has `verbosity`); threads are CES_N_JOBS (the forest's
trees and xgboost's hist trees do not depend on them); xgboost 3 builds trees by `hist`,
the author's 2015 xgboost by `exact` — version drift (20.10/7). Not carried over: the
prints and the submission file (lines 32–33).

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
ROC AUC, predictions are labels at the training part's class share (20.10/5).

Data: the competition's training frame as check-data built it (E65), cached as
<data_dir>/frame.parquet on first load.
"""

import os
from pathlib import Path
from typing import Any

import pandas as pd
import xgboost as xgb
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "benhamner/rf-xgboost-example"
COMPETITION = "flavours-of-physics"
TASK = "binary"
TARGET = "signal"
METRIC = "roc_auc"
MSS_COLUMNS = ("IPSig", "IP", "dira")  # 20.10/4
# The two models sit inside the blend; their settings are moved by name (PPS).
MODEL_PARAMS = ("xgb__min_child_weight", "rf__n_estimators")
SPLIT_SEED = kaggle.SPLIT_SEED
AUTHOR_SEED = 1

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))
LAST_FIVE = ("SPDhits", "production", "signal", "mass", "min_ANNmuon")


class AuthorFeatures(BaseEstimator, TransformerMixin):
    """Line 10: every column but id and the last five of training.csv."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorFeatures":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return X[[c for c in X.columns if c != "id" and c not in LAST_FIVE]]


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    rf = RandomForestClassifier(n_estimators=100, n_jobs=N_JOBS, random_state=AUTHOR_SEED)
    gbm = xgb.XGBClassifier(objective="binary:logistic", learning_rate=0.3, max_depth=5,
                            min_child_weight=3, subsample=0.7, colsample_bytree=0.7,
                            n_estimators=250, random_state=AUTHOR_SEED, n_jobs=N_JOBS)
    blend = VotingClassifier([("rf", rf), ("xgb", gbm)], voting="soft")
    return Pipeline([("features", AuthorFeatures()), ("model", blend)])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    features = frame.drop(columns=[TARGET])
    pipeline.fit(features.loc[~test], frame.loc[~test, TARGET])
    probabilities = pipeline.predict_proba(features.loc[test])[:, 1]
    metric = roc_auc_score(frame.loc[test, TARGET], probabilities)
    labels = kaggle.labels_at_share(probabilities, float(frame.loc[~test, TARGET].mean()))
    return RunResult(float(metric), frame.index[test].to_numpy(), labels)
