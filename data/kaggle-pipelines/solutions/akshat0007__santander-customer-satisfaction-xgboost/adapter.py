"""CES adapter: Kaggle kernel akshat0007/santander-customer-satisfaction-xgboost (E70, 01.11.2026).

santander-customer-satisfaction: whether a customer is unsatisfied. The notebook's model
re-expressed as a scikit-learn Pipeline; the notebook is not executed. Cell numbers are
those of santander-customer-satisfaction-xgboost.ipynb.

  frame    — the training table without ID (cell 1); every other column is a feature in
             the table's order (cell 4).
  split    — the author fits on 90 % of the table: train_test_split(stratify=y,
             test_size=0.10) with no random_state, so it draws from numpy's global
             generator, seeded with 42 in cell 0 and untouched before cell 5. Here it is
             the same call with RandomState(42 + model_seed) on the training part of the
             shared split, in `run`, and the model sees the rows in the order the split
             returns them, as the author's does. The tenth set aside is used only for the
             author's printed scores (cells 10–12) and not at all here.
  model    — XGBClassifier with library defaults and scale_pos_weight=1 (cells 7, 9).
             The defaults draw no rows or columns, so its seed changes nothing; only the
             split moves with the seed.

Not carried over: shape and class-share displays, the pie chart (cells 2, 3, 8); the
confusion matrix, classification report and ROC AUC on hard labels of the author's tenth
(cells 10–12); the submission (cells 13–17), which writes labels at 0.5 of the test set.

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
ROC AUC, predictions are labels at the training part's class share (20.10/5).

Data: the competition's training frame as check-data built it (E65), cached as
<data_dir>/frame.parquet on first load.
"""

import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "akshat0007/santander-customer-satisfaction-xgboost"
COMPETITION = "santander-customer-satisfaction"
TASK = "binary"
TARGET = "TARGET"
METRIC = "roc_auc"
MSS_COLUMNS = ("var15", "saldo_medio_var5_hace2", "saldo_medio_var5_ult1")  # 20.10/4
SPLIT_SEED = kaggle.SPLIT_SEED
AUTHOR_SEED = 42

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
    return Pipeline([("model", XGBClassifier(scale_pos_weight=1, random_state=0, n_jobs=N_JOBS))])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    features = frame.drop(columns=[TARGET, "ID"])
    y = frame[TARGET]
    X_fit, _, y_fit, _ = train_test_split(
        features.loc[~test], y.loc[~test], stratify=y.loc[~test], test_size=0.10,
        random_state=np.random.RandomState(AUTHOR_SEED + model_seed),
    )
    pipeline.fit(X_fit, y_fit)
    probabilities = pipeline.predict_proba(features.loc[test])[:, 1]
    metric = roc_auc_score(y.loc[test], probabilities)
    labels = kaggle.labels_at_share(probabilities, float(y.loc[~test].mean()))
    return RunResult(float(metric), frame.index[test].to_numpy(), labels)
