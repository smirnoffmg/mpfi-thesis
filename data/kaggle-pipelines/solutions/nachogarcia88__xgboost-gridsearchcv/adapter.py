"""CES adapter: Kaggle kernel nachogarcia88/xgboost-gridsearchcv (E70, 01.11.2026).

flavours-of-physics: whether a decay is the signal τ → μμμ. The notebook's XGBoost model
re-expressed as a scikit-learn Pipeline; the notebook is not executed. Cell numbers are
those of xgboost-gridsearchcv.ipynb.

  features — the nine features of add_features (cell 7: flight distance significance and
             its square, IP·dira, the two IP ratios, the largest DOCA, the smallest
             IsoBDT and isolation, FlightDistance/LifeTime), added to every row
             (cell 9), then every column but those of filter_out (cell 11: id,
             min_ANNmuon, production, mass, signal, SPDhits, isolationb, isolationc,
             DOCAone/two/three, CDF1–3), in the order of the table and the new columns
             after it. min_ANNmuon, production and mass are not in the competition's
             frame (12.10/12) and are filtered out by the author anyway: the same 46
             columns as on the full training.csv.
  model    — xgb.XGBClassifier() with the library's defaults, fitted on all training
             rows (cell 13). The cell also builds a `params` dict (max_depth 8,
             min_child_weight 3, learning_rate 0.1, 300 trees, subsample 0.9,
             colsample_bytree 0.5, nthread 4) but never passes it to the model: the
             author's error is kept, as in E70 for scirpus/python-xgb-lb-41047, so the
             model is the default one. The kernel's title says GridSearchCV; there is
             none in the notebook.

The defaults are those of today's xgboost (20.10/7): 100 trees, max_depth 6, eta 0.3,
`hist` trees; the author's 2018 xgboost had 100 trees, max_depth 3, eta 0.1, `exact` —
version drift. Without subsampling the model does not depend on its seed; the model seed
is set on random_state all the same, the author's is the default 0. Threads are
CES_N_JOBS (hist trees do not depend on them). Not carried over: the listing of
../input (cell 1), the roc_curve/auc import (cell 3, unused), check_agreement and
check_correlation (cells 5, 9: read and given the features, never used afterwards),
the submission (cells 15–16).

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
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "nachogarcia88/xgboost-gridsearchcv"
COMPETITION = "flavours-of-physics"
TASK = "binary"
TARGET = "signal"
METRIC = "roc_auc"
MSS_COLUMNS = ("IPSig", "IP", "dira")  # 20.10/4
SPLIT_SEED = kaggle.SPLIT_SEED
AUTHOR_SEED = 0

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))
FILTER_OUT = ('id', 'min_ANNmuon', 'production', 'mass', 'signal', 'SPDhits', 'isolationb',
              'isolationc', 'DOCAone', 'DOCAtwo', 'DOCAthree', 'CDF1', 'CDF2', 'CDF3')


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df['flight_dist_sig'] = df['FlightDistance']/df['FlightDistanceError']
    df['flight_dist_sig2'] = (df['FlightDistance']/df['FlightDistanceError'])**2
    df['NEW_IP_dira'] = df['IP']*df['dira']
    df['p0p2_ip_ratio'] = df['IP']/df['IP_p0p2']
    df['p1p2_ip_ratio'] = df['IP']/df['IP_p1p2']
    df['DCA_MAX'] = df.loc[:, ['DOCAone', 'DOCAtwo', 'DOCAthree']].max(axis=1)
    df['iso_bdt_min'] = df.loc[:, ['p0_IsoBDT', 'p1_IsoBDT', 'p2_IsoBDT']].min(axis=1)
    df['iso_min'] = df.loc[:, ['isolationa', 'isolationb', 'isolationc', 'isolationd', 'isolatione', 'isolationf']].min(axis=1)
    df['NEW_FD_LT'] = df['FlightDistance']/df['LifeTime']
    return df


class AuthorFeatures(BaseEstimator, TransformerMixin):
    """Cells 7–11: the nine new features, then every column not in filter_out."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorFeatures":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = add_features(X.copy())
        return df[[f for f in df.columns if f not in FILTER_OUT]]


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    model = xgb.XGBClassifier(random_state=AUTHOR_SEED, n_jobs=N_JOBS)
    return Pipeline([("features", AuthorFeatures()), ("model", model)])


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
