"""CES adapter: Kaggle kernel edguy99/have-a-look-at-the-tree (E70, 04.11.2026).

flavours-of-physics: whether a decay is the signal (tau -> 3 mu). The script's random
forest re-expressed as a scikit-learn Pipeline; the script is not executed. Line numbers
are those of have-a-look-at-the-tree.py.

  features — `training.columns[1:-5]` (line 13): in the Kaggle training table, every
             column between `id` and `SPDhits`, i.e. without `id`, `SPDhits` (line 12: it
             fails the agreement check) and the four last columns `production`, `signal`,
             `mass`, `min_ANNmuon`. The competition frame has the three train-only columns
             removed already (12.10/12), so the same 45 columns, in the same order, are
             what remains after dropping `id` and `SPDhits` from the features.
  model    — RandomForestClassifier(n_estimators=15, random_state=1) on those columns
             (lines 23–24), probabilities of the signal class (line 42).

Not carried over: the printout of each tree's structure (lines 26–38) and the submission
file (lines 43–44); `xgboost` is imported (line 4) but never used. The comments at lines
14–18 record leaderboard scores of other forest sizes; the script submits 15 trees.

The author's random_state 1 is the model seed here, so seed 1 is the author's run.

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
ROC AUC, predictions are labels at the training part's class share (20.10/5).
"""

import os
from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "edguy99/have-a-look-at-the-tree"
COMPETITION = "flavours-of-physics"
TASK = "binary"
TARGET = "signal"
METRIC = "roc_auc"
MSS_COLUMNS = ("IPSig", "IP", "dira")  # 20.10/4
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))
# Line 13 on the Kaggle layout: id, the features, SPDhits, production, signal, mass, min_ANNmuon;
# the frame has no train-only columns, the target is dropped in run, the rest go in order.
NOT_FEATURES = ("id", "SPDhits")


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    select = ColumnTransformer([("drop", "drop", list(NOT_FEATURES))], remainder="passthrough",
                               verbose_feature_names_out=False)
    model = RandomForestClassifier(n_estimators=15, random_state=1, n_jobs=N_JOBS)
    return Pipeline([("features", select), ("model", model)])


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
