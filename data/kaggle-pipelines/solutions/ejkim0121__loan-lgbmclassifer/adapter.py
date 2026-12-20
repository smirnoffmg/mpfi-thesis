"""CES adapter: Kaggle kernel ejkim0121/loan-lgbmclassifer (E70, 02.11.2026).

GiveMeSomeCredit: whether a borrower will be seriously delinquent within two years. The
notebook's single model re-expressed as a scikit-learn Pipeline; the notebook is not
executed. Cell numbers are those of loan-lgbmclassifer.ipynb.

  columns — the target and the row number "Unnamed: 0" are dropped, the other ten
            columns go to the model as read, gaps included (cells 1–4).
  model   — LGBMClassifier(colsample_bytree 0.5, subsample 0.8, num_leaves 20,
            n_estimators 1200, learning_rate 0.0075), the rest library defaults,
            fitted on all training rows (cell 6); its probability of class 1 is the
            submission (cells 9–10, 14–16).

The author gives the model no random_state; here the run's model seed is given to it
(decision 01.11 (a)). subsample without subsample_freq draws no bags, as in the
author's LightGBM; colsample_bytree does draw columns, from the seed.

Not carried over: listing of the input folder (cell 0), feature importances (cells
11–12), printing of heads (cells 17 and the head() calls), the submission file.

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
ROC AUC, predictions are labels at the training part's class share (20.10/5).
"""

import os
from pathlib import Path

import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "ejkim0121/loan-lgbmclassifer"
COMPETITION = "GiveMeSomeCredit"
TASK = "binary"
TARGET = "SeriousDlqin2yrs"
METRIC = "roc_auc"
MSS_COLUMNS = (  # 20.10/4
    "RevolvingUtilizationOfUnsecuredLines",
    "NumberOfTimes90DaysLate",
    "NumberOfTime30-59DaysPastDueNotWorse",
)
SPLIT_SEED = kaggle.SPLIT_SEED
ID = "Unnamed: 0"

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
    model = LGBMClassifier(colsample_bytree=0.5, subsample=0.8, num_leaves=20, n_estimators=1200,
                           learning_rate=0.0075, random_state=0, n_jobs=N_JOBS, verbose=-1)
    return Pipeline([("model", model)])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    features = frame.drop(columns=[TARGET, ID])
    pipeline.fit(features.loc[~test], frame.loc[~test, TARGET])
    probabilities = pipeline.predict_proba(features.loc[test])[:, 1]
    metric = roc_auc_score(frame.loc[test, TARGET], probabilities)
    labels = kaggle.labels_at_share(probabilities, float(frame.loc[~test, TARGET].mean()))
    return RunResult(float(metric), frame.index[test].to_numpy(), labels)
