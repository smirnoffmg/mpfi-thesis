"""CES adapter: Kaggle kernel scirpus/signal-is-for-the-birds (E70, 03.11.2026).

flavours-of-physics: whether a decay is the signal τ → μμμ. The script's XGBoost
regression on the scaled `production` column re-expressed as a scikit-learn Pipeline;
the script is not executed. Line numbers are those of signal-is-for-the-birds.py.

  target   — the author does not fit `signal`: y is `production` scaled to [0, 1] by a
             MinMaxScaler fitted on the training rows (lines 8, 14, 25). In training.csv
             production is -99 for every background decay and 1–10 for the signal, so
             y is 0 for the background and (production + 99) / 109, 0.917–1, for the
             signal. production is a column of the training table only (not in the
             test, dropped from the competition's frame, 12.10/12); it is joined back
             to the frame by id from training.csv, read for the training part only in
             `run`, and never reaches the features. A target of the training part's own
             rows, no holdout label reaches the model (02.11 (c)).
  features — FlightDistanceE = FlightDistance / FlightDistanceError (lines 13, 24, 51),
             appended last; every other column of training.csv but id, production,
             signal, mass, min_ANNmuon (lines 15–19) and the author's nonFeatures
             FlightDistanceError, IPSig, isolationc, iso, SPDhits (lines 21, 97–102), in
             the order of the table (line 23).
  log      — every feature whose range on the training rows is above 10 (lines 28–32):
             minus its minimum, then log1p. The minimum is that of the rows being
             transformed — the training rows' own in fit, the holdout's own for the
             holdout (lines 34–36, 53–56: test is shifted by its own minimum) — kept.
  scale    — StandardScaler fitted on the training rows (lines 60–65, 80–82).
  model    — xgb.train, reg:logistic, eta 0.01, subsample 0.6, colsample_bytree 0.6,
             min_child_weight 100, max_depth 7, scale_pos_weight 1, 500 rounds (lines
             104–111, 127–130). Here XGBRegressor with the same settings; its predictions are the
             scores of the submission (line 131).

The author sets no seed; xgboost's default seed is 0, so model seed 0 is the author's.
The watchlist with eval_metric auc on the training rows twice (train1 and train2 are the
same rows, lines 10–12, 123–126) only logs and stops nothing — not carried over. `silent` is
logging. Threads are CES_N_JOBS; xgboost 3 builds trees by `hist`, the author's 2015
xgboost by `exact` — version drift (20.10/7). The author's scikit-learn (0.16) scaled
the 1-D production as one column; current scikit-learn wants it 2-D. Not carried over:
the prints and the submission file (lines 38–39, 75–76, 78, 132–133).

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
ROC AUC against `signal`, predictions are labels at the training part's class share
(20.10/5).

Data: the competition's training frame as check-data built it (E65) plus `production`
by id from training.csv, cached as <data_dir>/frame.parquet on first load.
"""

import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, StandardScaler

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "scirpus/signal-is-for-the-birds"
COMPETITION = "flavours-of-physics"
TASK = "binary"
TARGET = "signal"
METRIC = "roc_auc"
MSS_COLUMNS = ("IPSig", "IP", "dira")  # 20.10/4
SPLIT_SEED = kaggle.SPLIT_SEED
AUTHOR_SEED = 0
FIT_TARGET = "production"

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))
NOT_FEATURES = ("id", "production", "signal", "mass", "min_ANNmuon",
                "FlightDistanceError", "IPSig", "isolationc", "iso", "SPDhits")


def _with_ratio(X: pd.DataFrame) -> pd.DataFrame:
    return X.assign(FlightDistanceE=X["FlightDistance"] / X["FlightDistanceError"])


class AuthorFeatures(BaseEstimator, TransformerMixin):
    """Lines 13–57: the features, and log1p of the wide ones after the batch's own minimum."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorFeatures":
        X = _with_ratio(X)
        self.features_ = [c for c in X.columns if c not in NOT_FEATURES]
        self.logfeatures_ = [c for c in self.features_ if X[c].max() - X[c].min() > 10]
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        X = _with_ratio(X)[self.features_].copy()
        for col in self.logfeatures_:
            X[col] = np.log1p(X[col] - X[col].min())
        return np.array(X)


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    raw = Path(kaggle.frame_cli.DATA_DIR) / COMPETITION / "data" / "training.csv.zip"
    production = pd.read_csv(raw, usecols=["id", FIT_TARGET]).set_index("id")[FIT_TARGET]
    frame[FIT_TARGET] = frame["id"].map(production)
    if frame[FIT_TARGET].isna().any():
        raise ValueError("production missing for some ids")
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    model = xgb.XGBRegressor(objective="reg:logistic", learning_rate=0.01, subsample=0.6,
                             colsample_bytree=0.6, min_child_weight=100, max_depth=7,
                             scale_pos_weight=1, n_estimators=500, random_state=AUTHOR_SEED,
                             n_jobs=N_JOBS)
    return Pipeline([("features", AuthorFeatures()), ("scale", StandardScaler()),
                     ("model", model)])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    features = frame.drop(columns=[TARGET, FIT_TARGET])
    production = frame.loc[~test, FIT_TARGET].to_numpy(dtype=float).reshape(-1, 1)
    y = MinMaxScaler().fit_transform(production).ravel()
    pipeline.fit(features.loc[~test], y)
    scores = pipeline.predict(features.loc[test])
    metric = roc_auc_score(frame.loc[test, TARGET], scores)
    labels = kaggle.labels_at_share(scores, float(frame.loc[~test, TARGET].mean()))
    return RunResult(float(metric), frame.index[test].to_numpy(), labels)
