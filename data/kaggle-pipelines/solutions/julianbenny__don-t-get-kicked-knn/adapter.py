"""CES adapter: Kaggle kernel julianbenny/don-t-get-kicked-knn (E70, transfer of 03.11.2026).

DontGetKicked: whether a car bought at auction is a bad buy. The notebook's model
re-expressed as a scikit-learn Pipeline; the notebook is not executed. Cell numbers are
those of don-t-get-kicked-knn.ipynb.

  prepare — Model, Trim, SubModel (cells 8–9), WheelTypeID (cell 17), the eight MMR
            prices (cell 31) and PurchDate (cell 33) dropped; gaps in Color, Transmission,
            WheelType, Nationality, Size, TopThreeAmericanName, PRIMEUNIT and AUCGUART take
            a label of their own (cells 12, 16, 19–30); on the training rows only, "Manual"
            becomes "MANUAL" (cell 14, kept as written); every numeric column of the
            training table (cell 37) divided by its maximum, the test rows by the test's
            own maximum (cell 38); one-hot coding of each table apart (cells 40–43), then
            training columns missing from the test added to it as zeros and the other way
            round, test columns put in training order (cells 46–51). The table being
            predicted is therefore part of the preparation: it is given to the step before
            fitting (`held`).
  model   — KNeighborsClassifier(n_neighbors=7) on 75 % of the training rows, the
            unseeded train_test_split of cells 53–54 seeded with the model seed (decision
            of 01.11 (a)) (cell 56).

Not transferred: the listing of /kaggle/input (cell 0), heads, shapes, value counts and
dtypes (cells 1–7, 10–11, 13, 15, 18, 20, 22, 24, 26, 28–29, 32, 34–36, 39, 41–42, 44–45,
48–50, 55), the score on the author's own split (cell 56, last line) and the submission
file (cells 57–60). The submission carries labels (knn.predict); for ROC AUC the
neighbours' share (predict_proba) is taken, as in chromerai/submission01.

Strings are read as object columns, as pandas did when the notebook was written; the
in-place fillna/replace on a column becomes an assignment, which is what the author's
pandas did (20.10/7).

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
ROC AUC on the neighbours' share, predictions are labels at the training part's class
share (20.10/5).

Data: the competition's training frame (`kaggle.competition_frame`), cached as
<data_dir>/frame.parquet on first load.
"""

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "julianbenny/don-t-get-kicked-knn"
COMPETITION = "DontGetKicked"
TASK = "binary"
TARGET = "IsBadBuy"
METRIC = "roc_auc"
MSS_COLUMNS = ("VehOdo", "WheelType", "Model")  # 20.10/4
SPLIT_SEED = kaggle.SPLIT_SEED

LABELS = {'Color': 'ColorUnknown', 'Transmission': 'Trans_unk', 'WheelType': 'WheelType_unk',
          'Nationality': 'Nationality_unk', 'Size': 'Size_unk', 'TopThreeAmericanName': 'TOP_unk',
          'PRIMEUNIT': 'Prime_unk', 'AUCGUART': 'AU_unk'}
MMR = ['MMRAcquisitionAuctionAveragePrice', 'MMRAcquisitionAuctionCleanPrice',
       'MMRAcquisitionRetailAveragePrice', 'MMRAcquisitonRetailCleanPrice',
       'MMRCurrentAuctionAveragePrice', 'MMRCurrentAuctionCleanPrice',
       'MMRCurrentRetailAveragePrice', 'MMRCurrentRetailCleanPrice']


def _clean(df: pd.DataFrame, training: bool) -> pd.DataFrame:
    df = df.astype({c: object for c in df.columns if pd.api.types.is_string_dtype(df[c])})
    df = df.drop(columns=['Model', 'Trim', 'SubModel'])
    if training:
        df['Transmission'] = df['Transmission'].replace("Manual", "MANUAL")
    df = df.drop(columns=['WheelTypeID'])
    for col, label in LABELS.items():
        df[col] = df[col].fillna(value=label)
    return df.drop(columns=MMR + ['PurchDate'])


def _scaled_dummies(df: pd.DataFrame, not_categorical: Any, categorical: Any) -> pd.DataFrame:
    for i in not_categorical:
        df[i] = df[i] / max(df[i])
    for i in categorical:
        dummies = pd.get_dummies(df[i])
        dummies.columns = str(i) + '_' + dummies.columns
        df = pd.concat([df, dummies], axis=1)
        df = df.drop(i, axis=1)
    return df


class PairPrepare(BaseEstimator, TransformerMixin):
    """Cells 8–51: training and test rows prepared apart, columns aligned both ways."""

    def __init__(self, held: Any = None) -> None:
        self.held = held

    def fit(self, X: pd.DataFrame, y: Any = None) -> "PairPrepare":
        train = _clean(X.copy(), training=True)
        test = _clean(self.held.copy(), training=False)
        features = train.drop(['RefId'], axis=1)
        not_categorical = features.columns[features.dtypes != 'object']
        categorical = features.columns[features.dtypes == 'object']
        train = _scaled_dummies(train, not_categorical, categorical)
        test = _scaled_dummies(test, not_categorical, categorical)
        for i in train.columns:
            if i not in test.columns:
                test[i] = np.zeros(len(test))
        for i in test:
            if i not in train.columns:
                train[i] = np.zeros(len(train))
        self.columns_ = list(train.columns)
        self.train_, self.test_ = train, test[self.columns_]
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        source = self.train_ if len(X) == len(self.train_) and X.index.equals(self.train_.index) else self.test_
        return source.drop(columns=['RefId'])


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    return Pipeline([("prepare", PairPrepare()), ("model", KNeighborsClassifier(n_neighbors=7))])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    train, held = frame.loc[~test], frame.loc[test].drop(columns=[TARGET])
    if "prepare" in pipeline.named_steps:
        pipeline.set_params(prepare__held=held)
    prepare, model = pipeline[:-1], pipeline.steps[-1][1]
    X = prepare.fit_transform(train.drop(columns=[TARGET]))
    X_train, _, y_train, _ = train_test_split(X, train[TARGET], random_state=model_seed)
    model.fit(X_train, y_train)
    probabilities = model.predict_proba(prepare.transform(held))[:, 1]
    metric = roc_auc_score(frame.loc[test, TARGET], probabilities)
    labels = kaggle.labels_at_share(probabilities, float(frame.loc[~test, TARGET].mean()))
    return RunResult(float(metric), frame.index[test].to_numpy(), labels)
