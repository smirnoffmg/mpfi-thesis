"""CES adapter: Kaggle kernel omarelgabry/homesite-customer-predictions (E70, 05.11.2026).

homesite-quote-conversion: whether a quoted customer buys the insurance plan. The
notebook's XGBoost model re-expressed as a scikit-learn Pipeline; the notebook is not
executed. Cell numbers are those of homesite-customer-predictions.ipynb.

  features — cell 3 drops QuoteNumber; cell 4 turns Original_Quote_Date into Year,
             Month and Week (int of characters 0–4, 5–7, 8–10 of the string) and drops
             it; cell 8 fills every gap with -1; cell 9 label-encodes each column that is
             text in the training frame, over the sorted union of the training and the
             test values (np.unique of the two lists). Like the author's, it is fitted on
             every row at once: the training part first, the holdout after
             (`first_part` rows), so the codes of training rows depend on the holdout's
             values too.
  model    — xgb.train with {"objective": "binary:logistic"} and 20 rounds (cell 11),
             every other setting the library default; the run's seed replaces the
             library's default seed 0 (no subsampling, so it changes nothing).

Not carried over: the previews and info (cells 1–2 print only), the count plots (cells
5–7, nothing they compute reaches the model), the unused imports of other estimators
(cell 0), the submission file (cell 12).

Behaviour on today's libraries (20.10/7), the same as the E71 check gives the original:
text columns are object columns, as pandas read them in 2015 (pandas 3 reads them as
`str`, which cell 9's `dtype == 'object'` test would skip and cell 8's -1 fill refuses).

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric ROC
AUC on the probabilities the author submits, predictions are labels at the training
part's class share (20.10/5).

Data: the competition's training frame as check-data built it (E65), cached as
<data_dir>/frame.parquet on first load.
"""

import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn import preprocessing
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "omarelgabry/homesite-customer-predictions"
COMPETITION = "homesite-quote-conversion"
TASK = "binary"
TARGET = "QuoteConversion_Flag"
METRIC = "roc_auc"
MSS_COLUMNS = ("SalesField8", "SalesField5", "Field7")  # 20.10/4
# The booster's settings live inside the wrapper; mpfi moves them by name (PPS).
MODEL_PARAMS = ("num_boost_round",)
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))


def _dates(df: pd.DataFrame) -> pd.DataFrame:
    df['Year'] = df['Original_Quote_Date'].apply(lambda x: int(str(x)[:4]))
    df['Month'] = df['Original_Quote_Date'].apply(lambda x: int(str(x)[5:7]))
    df['Week'] = df['Original_Quote_Date'].apply(lambda x: int(str(x)[8:10]))
    return df.drop(['Original_Quote_Date'], axis=1)


class AuthorFeatures(BaseEstimator, TransformerMixin):
    """Cells 3, 4, 8 and 9 over every row; text codes over the training and test values."""

    def __init__(self, first_part: int = 0) -> None:
        self.first_part = first_part

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorFeatures":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.astype({c: object for c in X.columns if pd.api.types.is_string_dtype(X[c])})
        cut = self.first_part or len(X)
        train = _dates(X.iloc[:cut].drop(['QuoteNumber'], axis=1))
        test = _dates(X.iloc[cut:].copy())
        train = train.fillna(-1)
        test = test.fillna(-1)
        for f in train.columns:
            if train[f].dtype == 'object':
                lbl = preprocessing.LabelEncoder()
                lbl.fit(np.unique(list(train[f].values) + list(test[f].values)))
                train[f] = lbl.transform(list(train[f].values))
                test[f] = lbl.transform(list(test[f].values))
        return pd.concat([train, test.drop("QuoteNumber", axis=1)])


class AuthorXGB(ClassifierMixin, BaseEstimator):
    """Cell 11: xgb.train with the binary logistic objective and 20 rounds."""

    def __init__(self, num_boost_round: int = 20, random_state: int = 0) -> None:
        self.num_boost_round = num_boost_round
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y: Any) -> "AuthorXGB":
        self.classes_ = np.unique(y)
        params = {"objective": "binary:logistic", "seed": self.random_state, "nthread": N_JOBS}
        self.booster_ = xgb.train(params, xgb.DMatrix(X, np.asarray(y)), self.num_boost_round)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        positive = self.booster_.predict(xgb.DMatrix(X))
        return np.column_stack([1 - positive, positive])

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.classes_[(self.predict_proba(X)[:, 1] >= 0.5).astype(int)]


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    return Pipeline([("features", AuthorFeatures()), ("model", AuthorXGB())])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    train, held = frame.loc[~test], frame.loc[test]
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    if "features" in pipeline.named_steps:
        pipeline.set_params(features__first_part=len(train))
    prepare, model = pipeline[:-1], pipeline.steps[-1][1]
    features = prepare.fit_transform(pd.concat([train, held]).drop(columns=[TARGET]))
    model.fit(features.iloc[:len(train)], train[TARGET].to_numpy())
    probabilities = model.predict_proba(features.iloc[len(train):])[:, 1]
    metric = roc_auc_score(held[TARGET], probabilities)
    labels = kaggle.labels_at_share(probabilities, float(train[TARGET].mean()))
    return RunResult(float(metric), held.index.to_numpy(), labels)
