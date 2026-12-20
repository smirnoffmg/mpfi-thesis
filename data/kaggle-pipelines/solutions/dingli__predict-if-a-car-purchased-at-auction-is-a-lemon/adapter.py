"""CES adapter: Kaggle kernel dingli/predict-if-a-car-purchased-at-auction-is-a-lemon (E70, 31.10.2026).

DontGetKicked: whether a car bought at auction is a bad buy. The notebook's chosen model
re-expressed as a scikit-learn Pipeline; the notebook is not executed. Cell numbers are
those of predict-if-a-car-purchased-at-auction-is-a-lemon.ipynb.

  select   — RefId, BYRNO, VNZIP1, PurchDate, Make, Model, SubModel, Trim, VNST, Color,
             WheelTypeID, the four MMR "Clean" prices and VehYear dropped (cell 13).
  prepare  — numeric columns (float64/int64 after the drop, cell 18): gaps take the mean
             of the training rows (SimpleImputer, cell 19), then MinMaxScaler fitted on
             the training rows (cell 23); text columns (cell 18): gaps become "Unknown"
             (cell 20), then OneHotEncoder fitted on the training rows, unseen values
             ignored (cell 22). Numeric columns first, one-hot columns after (cell 24).
  model    — LGBMClassifier with default settings, refitted on every training row
             (cells 29–30: the author names it the best and submits its probabilities).

Not carried over: EDA and plots (cells 5–11, 14, 17, 25), the comparison of six models on
the author's 85/15 split (cells 27–28; it only chose the model, which cell 30 refits from
scratch on all rows), the Keras network (cells 32–34; the author rejects it, cell 35),
the submission file. Strings are read as object columns, as pandas did when the notebook
was written (20.10/7), so the author's dtype selection sees them as text.

Randomness: LightGBM's defaults draw no bags and no feature subsets, so the model seed
changes nothing; it is passed to random_state anyway. LightGBM runs on CES_N_JOBS threads.

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
ROC AUC on the model's probability, predictions are labels at the training part's class
share (20.10/5).

Data: the competition's training frame as check-data built it (E65), cached as
<data_dir>/frame.parquet on first load.
"""

import os
from pathlib import Path
from typing import Any

import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "dingli/predict-if-a-car-purchased-at-auction-is-a-lemon"
COMPETITION = "DontGetKicked"
TASK = "binary"
TARGET = "IsBadBuy"
METRIC = "roc_auc"
MSS_COLUMNS = ("VehOdo", "WheelType", "Model")  # 20.10/4
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))

COLUMNS_TO_DROP = (
    ['RefId', 'BYRNO']
    + ['VNZIP1', 'PurchDate', 'Make', 'Model', 'SubModel', 'Trim', 'VNST', 'Color']
    + ['WheelTypeID']
    + ['MMRCurrentAuctionCleanPrice', 'MMRCurrentRetailCleanPrice', 'MMRAcquisitionAuctionCleanPrice',
       'MMRAcquisitonRetailCleanPrice', 'VehYear']
)


class DropColumns(BaseEstimator, TransformerMixin):
    """Cell 13; text columns as object, as the author's pandas read them."""

    def __init__(self, columns: tuple[str, ...] = tuple(COLUMNS_TO_DROP)) -> None:
        self.columns = columns

    def fit(self, X: pd.DataFrame, y: Any = None) -> "DropColumns":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.drop(columns=list(self.columns), errors="ignore")
        return X.astype({c: object for c in X.columns if pd.api.types.is_string_dtype(X[c])})


def build_pipeline() -> Pipeline:
    numeric = Pipeline([("impute", SimpleImputer(strategy="mean")), ("scale", MinMaxScaler())])
    text = Pipeline([
        ("fill", SimpleImputer(strategy="constant", fill_value="Unknown")),
        ("onehot", OneHotEncoder(sparse_output=False, handle_unknown="ignore")),
    ])
    prepare = ColumnTransformer([
        ("numeric", numeric, make_column_selector(dtype_include=["float64", "int64"])),
        ("text", text, make_column_selector(dtype_include=object)),
    ])
    return Pipeline([
        ("select", DropColumns()),
        ("prepare", prepare),
        ("model", LGBMClassifier(random_state=0, n_jobs=N_JOBS, verbose=-1)),
    ])


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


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
