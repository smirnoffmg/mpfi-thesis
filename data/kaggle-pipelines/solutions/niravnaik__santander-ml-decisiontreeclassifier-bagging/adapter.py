"""CES adapter: Kaggle kernel niravnaik/santander-ml-decisiontreeclassifier-bagging (E70, 05.11.2026).

santander-customer-satisfaction: whether a customer is unsatisfied. The notebook's last
submission re-expressed as a scikit-learn Pipeline; the notebook itself is not executed.
Cell numbers are those of the .ipynb.

  features — every column of train.csv but ID (read as the index, `index_col=0`, cell 2)
             and TARGET, in the file's order; no preprocessing.
  model    — GridSearchCV (ROC AUC, cell 6) over BaggingClassifier(DecisionTreeClassifier)
             with base max_depth in [None, 3, 5], min_samples_leaf 1–5, min_samples_split
             2–6 and 10 or 15 bags; folds StratifiedKFold(5, shuffle, random_state 2022)
             (cell 3); the best combination refitted on all training rows; the score is
             its probability of the positive class (cell 6).

The notebook writes three submissions (cells 4, 5, 6) and names none as chosen; by 21.10/1
the last one, the bagged trees of cell 6, is carried over. The author seeds the tree and
the bagging with 2022 (cells 3, 6); here both take the run's model seed. The fold seed 2022
is the author's fixed split seed and stays.
Not carried over: the listing of /kaggle/input (cell 0), the single tree with its
cross_val_score (cell 4) and the tree grid search (cell 5) — earlier submissions that do
not feed cell 6 (BaggingClassifier clones the tree, so its fit in cell 4 does not reach it);
the submission files.

Library drift (20.10/7): `base_estimator` is `estimator` since scikit-learn 1.2 (the old
name was removed in 1.4); the grid's `base_estimator__` keys follow it.

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
ROC AUC, predictions are labels at the training part's class share (20.10/5).

Data: the competition's training frame as check-data built it (E65), cached as
<data_dir>/frame.parquet on first load.
"""

import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import BaggingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "niravnaik/santander-ml-decisiontreeclassifier-bagging"
COMPETITION = "santander-customer-satisfaction"
TASK = "binary"
TARGET = "TARGET"
METRIC = "roc_auc"
MSS_COLUMNS = ("var15", "saldo_medio_var5_hace2", "saldo_medio_var5_ult1")  # 20.10/4
SPLIT_SEED = kaggle.SPLIT_SEED
KEY = "ID"

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))

PARAM_GRID = {
    "estimator__max_depth": [None, 3, 5],
    "estimator__min_samples_leaf": np.arange(1, 6),
    "estimator__min_samples_split": np.arange(2, 7),
    "n_estimators": [10, 15],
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
    bagging = BaggingClassifier(estimator=DecisionTreeClassifier(random_state=2022), random_state=2022)
    kfold = StratifiedKFold(n_splits=5, shuffle=True, random_state=2022)
    search = GridSearchCV(bagging, param_grid=PARAM_GRID, scoring="roc_auc", cv=kfold, n_jobs=N_JOBS)
    return Pipeline([("model", search)])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    features = frame.drop(columns=[KEY, TARGET], errors="ignore")
    pipeline.fit(features.loc[~test], frame.loc[~test, TARGET])
    probabilities = pipeline.predict_proba(features.loc[test])[:, 1]
    metric = roc_auc_score(frame.loc[test, TARGET], probabilities)
    share = float(frame.loc[~test, TARGET].mean())
    labels = kaggle.labels_at_share(probabilities, share)
    return RunResult(float(metric), frame.index[test].to_numpy(), labels)
