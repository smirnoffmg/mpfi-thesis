"""CES adapter: Kaggle kernel vernondsouza123/predict-biological-response-through-lightgbm (E70 rules, 01.11.2026).

bioresponse: whether a molecule elicits a biological response. The notebook's one
submission `submission.csv` (cells 39–45) re-expressed as a scikit-learn Pipeline; the
notebook is not executed. Cell numbers are those of
predict-biological-response-through-lightgbm.ipynb.

  data  — every descriptor as is, Activity the target (cell 39: `Activity` dropped from
          the features, the rest kept in the file's order).
  scale — a MinMaxScaler per column, fitted on the training rows and applied to the test
          rows (cell 39: `fit_transform` on train, `transform` on test, column by column
          after `astype(float)`); one MinMaxScaler over the matrix computes the same per
          column.
  model — LGBMClassifier with the author's fixed settings (cell 40): subsample 0.9 every
          20 iterations, colsample_bytree 0.8, 200 leaves, max_depth 15, 700 trees,
          reg_alpha 1.1, reg_lambda 1.2, min_split_gain 0.4, random_state 314 (the run's
          model seed replaces it); fitted on all training rows (cell 41), the positive
          class's probability submitted (cells 42–45).

Not carried over: the EDA (cells 7–12), MinMax/PCA/t-SNE of the training table (cells
16–20), which only draw plots; the covariate-shift scan of cells 25–26, whose `drop_list`
nothing reads; the validation part of cells 28–37 (its own 80/20 split with
random_state 32, a commented-out RandomizedSearchCV, log loss, confusion matrix,
importance plot) — cell 40 fits the same settings anew on all training rows.
`silent=True` is dropped (LightGBM 4 removed it; it only muted logs), `verbose=-1` mutes
them instead. The author's n_jobs=2 becomes CES_N_JOBS.

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
ROC AUC, predictions are labels at the training part's class share (20.10/5).

Data: the competition's training frame as check-data built it (E65), cached as
<data_dir>/frame.parquet on first load.
"""

import os
from pathlib import Path

import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "vernondsouza123/predict-biological-response-through-lightgbm"
COMPETITION = "bioresponse"
TASK = "binary"
TARGET = "Activity"
METRIC = "roc_auc"
MSS_COLUMNS = ("D27", "D15", "D19")  # 20.10/4
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))
AUTHOR_SEED = 314
PARAMS = {
    "subsample_freq": 20,
    "subsample": 0.9,
    "reg_lambda": 1.2,
    "reg_alpha": 1.1,
    "num_leaves": 200,
    "n_estimators": 700,
    "min_split_gain": 0.4,
    "max_depth": 15,
    "colsample_bytree": 0.8,
}


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    model = LGBMClassifier(**PARAMS, random_state=AUTHOR_SEED, n_jobs=N_JOBS, verbose=-1)
    return Pipeline([("scale", MinMaxScaler()), ("model", model)])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    features = frame.drop(columns=[TARGET]).astype(float)
    pipeline.fit(features.loc[~test], frame.loc[~test, TARGET])
    probabilities = pipeline.predict_proba(features.loc[test])[:, 1]
    metric = roc_auc_score(frame.loc[test, TARGET], probabilities)
    labels = kaggle.labels_at_share(probabilities, float(frame.loc[~test, TARGET].mean()))
    return RunResult(float(metric), frame.index[test].to_numpy(), labels)
