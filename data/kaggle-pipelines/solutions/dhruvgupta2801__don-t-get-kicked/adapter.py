"""CES adapter: Kaggle kernel dhruvgupta2801/don-t-get-kicked (E70, 06.11.2026).

DontGetKicked: whether a car bought at auction is a bad buy. The notebook's model
re-expressed as a scikit-learn Pipeline; the notebook is not executed. Cell numbers are
those of don-t-get-kicked.ipynb (every cell is a code cell, counted from 0).

  prepare — Model, Trim, SubModel (cells 10, 12, 14) and WheelTypeID (cell 26) dropped;
            gaps in Color, Transmission, WheelType, Nationality, Size,
            TopThreeAmericanName, PRIMEUNIT and AUCGUART take a label of their own
            (cells 17, 24, 29, 33, 36, 39, 42, 44); on the training rows Transmission
            "Manual" becomes "MANUAL" (cell 22) and AUCGUART "AGREEN" becomes "GREEN", on
            the test rows AUCGUART "ARED" becomes "RED" (cell 43), kept as written; the
            eight MMR prices and PurchDate dropped (cells 45, 46); every numeric column
            other than RefId (which never reaches the model) divided by its maximum, the
            test rows by the test's own maximum (cells 52–53); one-hot coding of each
            table apart (cells 56, 60), then training columns missing from the test added
            to the test as zeros and the other way round, the test put in the training
            column order (cells 64, 65, 70). The table being predicted is therefore part
            of the preparation: it is given to the step before fitting (`held`).
  model   — KNeighborsClassifier(n_neighbors=11) on 75 % of the training rows,
            train_test_split(random_state 42) (cells 74, 75, 78); the held-out quarter
            is only scored (cell 79).

The author submits KNN.predict labels (cells 80–83) to a competition scored by Gini/AUC;
the adapter returns the neighbours' share of bad buys (predict_proba) instead, labels
taken at the training part's class share (20.10/5). Not transferred: inspection cells
(head, info, value_counts, shapes, the score of cell 79) and the submission file.

No randomness: the split seed 42 is the author's and stays fixed, KNN draws nothing, so
the model seed changes nothing. Strings are read as object columns and the column-wise
`inplace=True` fills and replaces are assignments, as pandas did when the notebook was
written (20.10/7, the same patches as the original's E71 run).

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
ROC AUC on the neighbours' share, predictions are labels at the training part's class
share (20.10/5).
"""

import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_limits

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "dhruvgupta2801/don-t-get-kicked"
COMPETITION = "DontGetKicked"
TASK = "binary"
TARGET = "IsBadBuy"
METRIC = "roc_auc"
MSS_COLUMNS = ("VehOdo", "WheelType", "Model")  # 20.10/4
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))

LABELS = {'Color': 'Color_Unknown', 'Transmission': 'Transmission_unk', 'WheelType': 'WheelType_unk',
          'Nationality': 'Nationality_unk', 'Size': 'Size_unk', 'TopThreeAmericanName': 'Top_unk',
          'PRIMEUNIT': 'Prime_unk'}
MMR = ['MMRAcquisitionAuctionAveragePrice', 'MMRAcquisitionAuctionCleanPrice', 'MMRAcquisitionRetailAveragePrice',
       'MMRAcquisitonRetailCleanPrice', 'MMRCurrentAuctionAveragePrice', 'MMRCurrentAuctionCleanPrice',
       'MMRCurrentRetailAveragePrice', 'MMRCurrentRetailCleanPrice']


def _clean(df: pd.DataFrame, training: bool) -> pd.DataFrame:
    df = df.astype({c: object for c in df.columns if pd.api.types.is_string_dtype(df[c])})
    df = df.drop(columns=['Model', 'Trim', 'SubModel', 'WheelTypeID'])
    for col, label in LABELS.items():
        if col == 'Transmission' and training:
            df[col] = df[col].replace("Manual", "MANUAL")
        df[col] = df[col].fillna(value=label)
    df['AUCGUART'] = df['AUCGUART'].replace("AGREEN", "GREEN") if training else df['AUCGUART'].replace("ARED", "RED")
    df['AUCGUART'] = df['AUCGUART'].fillna(value="AUC_unk")
    return df.drop(columns=MMR + ['PurchDate'])


def _scaled_dummies(df: pd.DataFrame, not_categorical: Any, categorical: Any) -> pd.DataFrame:
    for i in not_categorical:
        df[i] = df[i] / np.max(df[i])
    for i in categorical:
        dummies = pd.get_dummies(df[i])
        dummies.columns = str(i) + '_' + dummies.columns
        df = pd.concat([df, dummies], axis=1).drop(i, axis=1)
    return df


class PairPrepare(BaseEstimator, TransformerMixin):
    """Cells 10–70: training and test rows prepared apart, columns aligned both ways."""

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
        for i in test.columns:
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
    return Pipeline([("prepare", PairPrepare()), ("model", KNeighborsClassifier(n_neighbors=11))])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    train, held = frame.loc[~test], frame.loc[test].drop(columns=[TARGET])
    if "prepare" in pipeline.named_steps:
        pipeline.set_params(prepare__held=held)
    prepare, model = pipeline[:-1], pipeline.steps[-1][1]
    X = prepare.fit_transform(train.drop(columns=[TARGET]))
    X_train, _, y_train, _ = train_test_split(X, train[TARGET], random_state=42)
    with threadpool_limits(limits=N_JOBS):
        model.fit(X_train, y_train)
        probabilities = model.predict_proba(prepare.transform(held))[:, 1]
    metric = roc_auc_score(frame.loc[test, TARGET], probabilities)
    labels = kaggle.labels_at_share(probabilities, float(frame.loc[~test, TARGET].mean()))
    return RunResult(float(metric), frame.index[test].to_numpy(), labels)
