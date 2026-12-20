"""CES adapter: Kaggle kernel mikhailtokar/ml-rgr-dgk (E70, 04.11.2026).

DontGetKicked: whether a car bought at auction is a bad buy. The notebook's final model
re-expressed as a scikit-learn Pipeline; the notebook is not executed. Cell numbers are
those of ml-rgr-dgk.ipynb.

  prepare    — eighteen columns made categorical in each table apart (cell 10);
               WheelTypeID, PurchDate (cell 28), Model, Trim, SubModel, VNZIP1, VNST, Make,
               Color (cell 30) and six MMR prices with VehYear (cell 32) dropped by the
               author's typed lists; numeric gaps filled with the training medians
               (cell 37); `fillna(train.mode())` aligns the mode table by row label, so it
               fills only the first row(s) of each table (cell 38, kept); PRIMEUNIT,
               AUCGUART and WheelType gaps become a category "Unkown" (cell 40); on the
               training rows "Manual" becomes "MANUAL" (cell 47); AUCGUART and WheelType
               turned into category codes of each table's own categories (cell 49);
               one-hot coding of seven columns in each table apart (cell 51). RefId stays
               a feature. Both tables are prepared together, so the table being predicted
               is given to the step before fitting (`held`).
  oversample — the bad buys drawn with replacement up to the count of the good ones
               (cells 55–56); unseeded in the notebook, here drawn with the model seed
               (decision 01.11 a).
  model      — LGBMClassifier with default settings on every oversampled row (cells 68–69),
               random_state = model seed.

Not transferred: EDA, histograms and correlation plots (cells 7–24, 33–46, 50–54); the
logistic regression and its submission log_reg.csv (cells 60–64) — the author calls the
LightGBM model the final one (cell 66; 21.10/1); the submission file (cell 70).

Today's libraries (20.10/7), as the E71 check gives the original: medians over numeric
columns only (the author's pandas dropped categorical columns from a frame median);
replacing "Manual" by the existing category "MANUAL" also drops the category "Manual",
as the author's pandas did (pandas 3 keeps it unused, which would add an all-zero dummy
column to the training table only); the one-hot columns are taken in sorted order (the
author passes a set, whose order changes with the process's string hashing).

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
ROC AUC, predictions are labels at the training part's class share (20.10/5).
"""

import os
from pathlib import Path
from typing import Any

import lightgbm as lgb
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "mikhailtokar/ml-rgr-dgk"
COMPETITION = "DontGetKicked"
TASK = "binary"
TARGET = "IsBadBuy"
METRIC = "roc_auc"
MSS_COLUMNS = ("VehOdo", "WheelType", "Model")  # 20.10/4
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))

CATEGORICAL = ["Auction", "Make", "Model", "PurchDate", "Size", "Color", "Trim", "SubModel",
               "Transmission", "WheelType", "WheelTypeID", "Nationality", "TopThreeAmericanName",
               "PRIMEUNIT", "AUCGUART", "VNZIP1", "VNST", "IsOnlineSale"]
DROPPED = ["WheelTypeID", "PurchDate",
           "Model", "Trim", "SubModel", "VNZIP1", "VNST", "Make", "Color",
           "MMRCurrentAuctionAveragePrice", "MMRCurrentAuctionCleanPrice",
           "MMRCurrentRetailAveragePrice", "MMRCurrentRetailCleanPrice",
           "MMRAcquisitionAuctionCleanPrice", "MMRAcquisitonRetailCleanPrice", "VehYear"]
NEW_CATEGORY = ["PRIMEUNIT", "AUCGUART", "WheelType"]
CODES = ["AUCGUART", "WheelType"]
ONE_HOT = sorted(["Nationality", "TopThreeAmericanName", "Size", "Auction", "IsOnlineSale",
                  "Transmission", "PRIMEUNIT"])


def _author_prepare(train: pd.DataFrame, test: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Cells 10–51 in the author's order; row labels 0..n-1 as read from a csv."""
    train, test = train.reset_index(drop=True), test.reset_index(drop=True)
    for feature in CATEGORICAL:
        train[feature] = train[feature].astype("category")
        test[feature] = test[feature].astype("category")
    train, test = train.drop(columns=DROPPED), test.drop(columns=DROPPED)
    train = train.fillna(train.median(numeric_only=True))
    test = test.fillna(train.median(numeric_only=True))
    train = train.fillna(train.mode())
    test = test.fillna(train.mode())
    for c in NEW_CATEGORY:
        train[c] = train[c].cat.add_categories("Unkown").fillna(value="Unkown")
        test[c] = test[c].cat.add_categories("Unkown").fillna(value="Unkown")
    transmission = train["Transmission"].replace("Manual", "MANUAL")
    if "Manual" in transmission.cat.categories:
        transmission = transmission.cat.remove_categories("Manual")
    train["Transmission"] = transmission
    for c in CODES:
        train[c] = train[c].cat.codes
        test[c] = test[c].cat.codes
    train = pd.get_dummies(train, columns=ONE_HOT, prefix=ONE_HOT)
    test = pd.get_dummies(test, columns=ONE_HOT, prefix=ONE_HOT)
    return train, test


class PairPrepare(BaseEstimator, TransformerMixin):
    """Cells 10–51: training and test rows prepared together, each encoded on its own."""

    def __init__(self, held: Any = None) -> None:
        self.held = held

    def fit(self, X: pd.DataFrame, y: Any = None) -> "PairPrepare":
        self.train_, self.test_ = _author_prepare(X, self.held)
        self.train_index_ = X.index
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return self.train_ if X.index.equals(self.train_index_) else self.test_


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    return Pipeline([("prepare", PairPrepare()), ("model", lgb.LGBMClassifier())])


def _oversample(X: pd.DataFrame, y: pd.Series, seed: int) -> tuple[pd.DataFrame, pd.Series]:
    """Cells 55–56: good buys kept, bad buys drawn with replacement up to their count."""
    count_class_0 = int(y.value_counts().iloc[0])
    class_1 = X[y.to_numpy() == 1].sample(count_class_0, replace=True, random_state=seed)
    class_0 = X[y.to_numpy() == 0]
    return pd.concat([class_0, class_1], axis=0), pd.Series(
        [0] * len(class_0) + [1] * len(class_1), index=pd.concat([class_0, class_1]).index
    )


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    train, held = frame.loc[~test], frame.loc[test].drop(columns=[TARGET])
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    if "prepare" in pipeline.named_steps:
        pipeline.set_params(prepare__held=held)
    if "n_jobs" in pipeline.steps[-1][1].get_params():
        pipeline.steps[-1][1].set_params(n_jobs=N_JOBS)
    prepare, model = pipeline[:-1], pipeline.steps[-1][1]
    X = prepare.fit_transform(train.drop(columns=[TARGET]))
    y = train[TARGET].reset_index(drop=True)
    X_fit, y_fit = _oversample(X, y, model_seed)
    model.fit(X_fit, y_fit)
    probabilities = model.predict_proba(prepare.transform(held))[:, 1]
    metric = roc_auc_score(frame.loc[test, TARGET], probabilities)
    labels = kaggle.labels_at_share(probabilities, float(frame.loc[~test, TARGET].mean()))
    return RunResult(float(metric), frame.index[test].to_numpy(), labels)
