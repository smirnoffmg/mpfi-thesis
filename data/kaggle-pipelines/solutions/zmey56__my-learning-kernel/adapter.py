"""CES adapter: Kaggle kernel zmey56/my-learning-kernel (E70, 02.11.2026).

bioresponse: whether a molecule elicits a biological response. A Stepik exercise that
draws learning curves for two random forests and writes one submission. The model of
that submission is re-expressed here; the notebook is not executed. Cell numbers are
those of my-learning-kernel.ipynb.

  model — RandomForestClassifier(n_estimators 50, max_depth 10, random_state 1;
          cell 20) on every descriptor column, the target dropped (cell 11:
          `iloc[:, 1:]`, Activity is the first column), fitted on all training rows
          (cell 23); the submission is its predictions on test (cells 24–25,
          results_without_proba.csv).

The forest's seed is the run's model seed; the author's is 1.

Not carried over: EDA and the class shares (cells 6–10), the learning curves and their
plots (cells 15–17, 21–22: `learning_curve` clones the forest, the fitted model is not
touched), the shallow forest (max_depth 2; cells 14, 18), whose submission is commented
out — the written submission is the later one (21.10/1); the submission file itself.

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
ROC AUC on the forest's probabilities, predictions are labels at the training part's
class share (20.10/5). The author submits `predict`, labels at 0.5, under the column
PredictedProbability; the E71 check compares the probabilities of class 1.
"""

import os
from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "zmey56/my-learning-kernel"
COMPETITION = "bioresponse"
TASK = "binary"
TARGET = "Activity"
METRIC = "roc_auc"
MSS_COLUMNS = ("D27", "D15", "D19")  # 20.10/4
SPLIT_SEED = kaggle.SPLIT_SEED

AUTHOR_SEED = 1
N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    forest = RandomForestClassifier(n_estimators=50, max_depth=10, random_state=AUTHOR_SEED, n_jobs=N_JOBS)
    return Pipeline([("model", forest)])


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
