"""CES adapter: Kaggle kernel kashnitsky/topic-10-practice-with-logit-rf-and-lightgbm (E70, 06.11.2026).

forest-cover-type-prediction: the tree cover of a 30 m cell. A course notebook that tries a
logistic regression, a random forest and LightGBM on a 70/30 split of the training table,
tunes LightGBM in two grid searches and writes one submission (cells 33–36), from a
LightGBM whose settings the author typed in after the searches. That model is re-expressed
here as a scikit-learn Pipeline; the notebook is not executed. Cell numbers are those of
topic-10-practice-with-logit-rf-and-lightgbm.ipynb.

  features — every column of train.csv but the target; Id is the index (cell 6,
             index_col='Id'), so it is not a feature. No preprocessing.
  model    — LGBMClassifier(n_estimators 200, num_leaves 63, learning_rate 0.2,
             max_depth −1, n_jobs 4) with the library defaults otherwise, fitted on every
             training row (cells 33–34), predicting the classes (cell 35).

The author sets no seed on the submitted LightGBM, so it runs on LightGBM's default
seeds (data_random_seed 1, feature_fraction_seed 2, bagging_seed 3, drop_seed 4,
objective_seed 5, extra_seed 6). The run's model seed s is added to each of them, so
seed 0 is the author's run.

Not carried over: the listing, displays and class counts (cells 5, 7, 8); the 70/30
split (random_state 17) and everything fitted on it — logistic regression (13–16),
random forest and its importances (17–21), default LightGBM (22–24), the grid over
num_leaves × max_depth (26–30) and over learning_rate (32) — whose results the author
read and typed into cell 33 by hand; the submission file (cells 9, 36) and the final
importances (39).

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
accuracy (the competition's), predictions are the classes.
"""

import os
from pathlib import Path

import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.metrics import accuracy_score
from sklearn.pipeline import Pipeline

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "kashnitsky/topic-10-practice-with-logit-rf-and-lightgbm"
COMPETITION = "forest-cover-type-prediction"
TASK = "multiclass"
TARGET = "Cover_Type"
METRIC = "accuracy"
MSS_COLUMNS = ("Elevation", "Horizontal_Distance_To_Roadways", "Horizontal_Distance_To_Fire_Points")  # 20.10/4
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))
# LightGBM's own defaults; the run's seed is added to each (seed 0 = the author's run).
DEFAULT_SEEDS = {"data_random_seed": 1, "feature_fraction_seed": 2, "bagging_seed": 3,
                 "drop_seed": 4, "objective_seed": 5, "extra_seed": 6}


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    model = LGBMClassifier(n_estimators=200, num_leaves=63, learning_rate=0.2, max_depth=-1,
                           n_jobs=N_JOBS, **DEFAULT_SEEDS)
    return Pipeline([("model", model)])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    seeded = {f"model__{k}": v + model_seed for k, v in DEFAULT_SEEDS.items()}
    pipeline = pipeline.set_params(**seeded)
    features = frame.drop(columns=[TARGET, "Id"])
    pipeline.fit(features.loc[~test], frame.loc[~test, TARGET])
    predicted = pipeline.predict(features.loc[test])
    return RunResult(float(accuracy_score(frame.loc[test, TARGET], predicted)), frame.index[test].to_numpy(), predicted)
