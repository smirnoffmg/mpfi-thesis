"""CES adapter: Kaggle kernel kyuhwanjung2/don-tgetkicked-abl (E70).

DontGetKicked: whether a car bought at auction is a bad buy. The notebook's model
re-expressed as a scikit-learn Pipeline; the notebook is not executed. Cell numbers are
those of don-tgetkicked-abl.ipynb.

  encode — PurchDate parsed, its year and month appended as PurchYear and PurchMonth,
           PurchDate dropped (cells 17–18); every text column label encoded by a
           LabelEncoder fitted on the table being encoded, the test on its own (cell 21:
           codes of the two tables follow each table's own values, so the same text may
           get different codes in training and test — kept); gaps filled with -1 (cell 25).
           RefId stays a feature, as in the author's train2. Stateless: each table is
           encoded from its own values, so the step needs no fit.
  model  — RandomForestClassifier with sklearn's defaults (cell 26), probability of
           IsBadBuy (cells 27–28, 30).

Not transferred: printing and EDA (cells 0, 2–8, 16, 19, 24, 29, 31), commented-out
one-hot, label and CatBoost/XGBoost code (cells 7, 10–12, 15, 20, 22–23), the
submission file (cell 32).

The author's forest has no random_state (cell 26); it takes the run's model seed
(decision 01.11 (a)). n_jobs=-1 becomes CES_N_JOBS, which changes no result. Strings are
read as object columns, as pandas did when the notebook was written (20.10/7).

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
ROC AUC on the forest's probabilities, predictions are labels at the training part's
class share (20.10/5).
"""

import os
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "kyuhwanjung2/don-tgetkicked-abl"
COMPETITION = "DontGetKicked"
TASK = "binary"
TARGET = "IsBadBuy"
METRIC = "roc_auc"
MSS_COLUMNS = ("VehOdo", "WheelType", "Model")  # 20.10/4
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))


class OwnTableEncode(BaseEstimator, TransformerMixin):
    """Cells 17–25: date parts, label codes from the table's own values, gaps as -1."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "OwnTableEncode":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.astype({c: object for c in X.columns if pd.api.types.is_string_dtype(X[c])})
        df['PurchDate'] = pd.to_datetime(df['PurchDate'])
        df['PurchYear'] = df['PurchDate'].dt.year
        df['PurchMonth'] = df['PurchDate'].dt.month
        df = df.drop(columns=['PurchDate'])
        le = LabelEncoder()
        for i in df.columns[df.dtypes == object]:
            df[i] = le.fit_transform(list(df[i]))
        return df.fillna(-1)


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    return Pipeline([("encode", OwnTableEncode()), ("model", RandomForestClassifier(n_jobs=N_JOBS))])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    train, held = frame.loc[~test], frame.loc[test].drop(columns=[TARGET])
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline.set_params(**seeded)
    pipeline.fit(train.drop(columns=[TARGET]), train[TARGET])
    probabilities = pipeline.predict_proba(held)[:, 1]
    metric = roc_auc_score(frame.loc[test, TARGET], probabilities)
    labels = kaggle.labels_at_share(probabilities, float(frame.loc[~test, TARGET].mean()))
    return RunResult(float(metric), frame.index[test].to_numpy(), labels)
