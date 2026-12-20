"""CES adapter: Kaggle kernel ashtcoder/bio-response (E70 rules, 01.11.2026).

bioresponse: whether a molecule elicits a biological response. The notebook's submission
`submit_gb.csv` (cells 40–45) re-expressed as a scikit-learn Pipeline; the notebook is
not executed. Cell numbers are those of bio-response.ipynb.

  data  — every descriptor as is, Activity the target (cell 40: `Activity` dropped from
          the features, the rest kept in the file's order).
  scale — a MinMaxScaler per column, fitted on the rows it scales: the training rows on
          the training rows, the test rows on the test rows (cell 40 calls
          `fit_transform` on each part apart). So `transform` rescales every batch by its
          own minimum and maximum, as the author's loop does; nothing is kept from fit.
  model — LGBMClassifier with the author's fixed settings (cell 41): subsample 0.9 every
          20 iterations, colsample_bytree 0.7, 50 leaves, max_depth 20, 100 trees,
          reg_alpha 1.2, reg_lambda 1.1, min_split_gain 0.3, random_state 23 (the run's
          model seed replaces it); fitted on all training rows (cell 42), the positive
          class's probability submitted (cells 43–45).

Not carried over: the EDA (cells 4–18), MinMax/PCA/t-SNE of the training table (cells
20–24) and the covariate-shift scan of cells 26–27, whose `drop_list` nothing reads; the
validation part of cells 29–38 (its own 80/20 split, a RandomizedSearchCV whose best
parameters are not used — cell 41 hard-codes its settings — log loss, confusion matrix,
importance plot); the commented-out KNN, tree and forest of cells 48–57 and the cells
59–76 that score and submit that forest. Those cells cannot run: `y_pred` and
`RandomForest` are defined only in commented-out code, so the notebook stops with a
NameError at cell 59, after `submit_gb.csv` is written. That LightGBM submission is the
last one the notebook produces (21.10/1). `silent=True` is dropped (LightGBM 4 removed it;
it only muted logs), `verbose=-1` mutes them instead. The author's n_jobs=2 becomes
CES_N_JOBS.

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
ROC AUC, predictions are labels at the training part's class share (20.10/5).

Data: the competition's training frame as check-data built it (E65), cached as
<data_dir>/frame.parquet on first load.
"""

import os
from pathlib import Path
from typing import Any

import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "ashtcoder/bio-response"
COMPETITION = "bioresponse"
TASK = "binary"
TARGET = "Activity"
METRIC = "roc_auc"
MSS_COLUMNS = ("D27", "D15", "D19")  # 20.10/4
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))
AUTHOR_SEED = 23
PARAMS = {
    "subsample_freq": 20,
    "subsample": 0.9,
    "reg_lambda": 1.1,
    "reg_alpha": 1.2,
    "num_leaves": 50,
    "n_estimators": 100,
    "min_split_gain": 0.3,
    "max_depth": 20,
    "colsample_bytree": 0.7,
}


class OwnMinMax(BaseEstimator, TransformerMixin):
    """Cell 40: each part scaled to [0, 1] by its own column minima and maxima."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "OwnMinMax":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        scaled = MinMaxScaler().fit_transform(X.astype(float).to_numpy())
        return pd.DataFrame(scaled, columns=X.columns, index=X.index)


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
    return Pipeline([("scale", OwnMinMax()), ("model", model)])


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
