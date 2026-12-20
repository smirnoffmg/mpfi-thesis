"""CES adapter: Kaggle kernel akouaorsot/santander-customer-satisfaction-classification (E70, 03.11.2026).

santander-customer-satisfaction: whether a customer is unsatisfied. The notebook's final
model re-expressed as an imblearn Pipeline; the notebook is not executed. Cell numbers
are those of santander-customer-satisfaction-classification.ipynb.

  frame    — the training table (cell 3); every column but TARGET is a feature in the
             table's order, ID included: cell 11 drops only TARGET, and cell 25 predicts
             on the test table with its ID column.
  over     — RandomOverSampler(sampling_strategy=0.5) (cells 11–12): the minority class
             is resampled to half the majority.
  under    — RandomUnderSampler(sampling_strategy=0.8) on the result (cells 11–12): the
             majority class is cut to minority / 0.8.
  model    — RandomForestClassifier with library defaults (cell 25), fitted on the
             resampled rows; the submission is its predict_proba[:, 1].

Seeds (user decision 01.11 a): the notebook seeds only Python's `random` (cell 2), which
none of these steps uses; both samplers and the forest draw from numpy's global
generator. Here all three take the model seed.

Not carried over: EDA and the pie chart (cells 3–7); the SMOTE and NearMiss resamplings in
`class_imbalance` (cell 11), whose output is only printed and thrown away; the dimensionality
reduction (cell 14, called only in the commented-out cell 15); the cross-validated model
comparisons (cells 17, 19, 20), printed only; `hyperparameter_tuning` (cell 23), defined and
never called; the submission file (cell 25). The samplers run on the training part only,
as the author's run on the whole training table and never on test.

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
ROC AUC, predictions are labels at the training part's class share (20.10/5).

Data: the competition's training frame as check-data built it (E65), cached as
<data_dir>/frame.parquet on first load.
"""

import os
from pathlib import Path

import pandas as pd
from imblearn.over_sampling import RandomOverSampler
from imblearn.pipeline import Pipeline
from imblearn.under_sampling import RandomUnderSampler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "akouaorsot/santander-customer-satisfaction-classification"
COMPETITION = "santander-customer-satisfaction"
TASK = "binary"
TARGET = "TARGET"
METRIC = "roc_auc"
MSS_COLUMNS = ("var15", "saldo_medio_var5_hace2", "saldo_medio_var5_ult1")  # 20.10/4
SPLIT_SEED = kaggle.SPLIT_SEED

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
    return Pipeline([
        ("over", RandomOverSampler(sampling_strategy=0.5, random_state=0)),
        ("under", RandomUnderSampler(sampling_strategy=0.8, random_state=0)),
        ("model", RandomForestClassifier(random_state=0, n_jobs=N_JOBS)),
    ])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    features = frame.drop(columns=[TARGET])
    y = frame[TARGET]
    pipeline.fit(features.loc[~test], y.loc[~test])
    probabilities = pipeline.predict_proba(features.loc[test])[:, 1]
    metric = roc_auc_score(y.loc[test], probabilities)
    labels = kaggle.labels_at_share(probabilities, float(y.loc[~test].mean()))
    return RunResult(float(metric), frame.index[test].to_numpy(), labels)
