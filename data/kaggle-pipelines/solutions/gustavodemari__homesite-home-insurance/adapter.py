"""CES adapter: Kaggle kernel gustavodemari/homesite-home-insurance (E70, 03.11.2026).

homesite-quote-conversion: whether a quoted customer buys the insurance plan. The
notebook's randomized search over XGBoost re-expressed as a scikit-learn Pipeline; the
notebook is not executed. Cell numbers are those of homesite-home-insurance.ipynb
(0-based, as tools/to_script.py counts them).

  split    — half of the training part, stratified by the target, random_state 42
             (cell 8); the model sees only this half, in the split's shuffled order
             (the order sets the folds of the search). Done in `run`, which hands the
             features the half, then the rest of the training part, then the holdout.
  features — the author's preparation, kept as written (cells 7, 9–18): QuoteNumber
             dropped (cell 7); the columns with gaps in the half (cell 9) filled with
             the mode of the whole training part (cell 11); the holdout's columns with
             gaps (cell 10) filled with the holdout's own mode (cell 12, the author's
             treatment of test, kept); year, month and weekday of Original_Quote_Date
             appended and the date dropped (cells 13–17); every text column label encoded
             over the sorted union of the half's and the holdout's values (cell 18).
             Fitted on every row at once (`fit_part` rows of the half, `first_part` rows
             of the training part, the holdout after), as the author's train/test pair;
             only the half and the holdout come out.
  model    — RandomizedSearchCV over XGBClassifier: learning_rate 0.1/0.001, max_depth
             3/6, n_estimators 100/200/300, objective binary:logistic; 3 of the 12
             combinations, ROC AUC on unshuffled 3-fold stratified CV (the default cv of
             the author's sklearn.grid_search), refitted on the whole half (cells 19–21);
             predict_proba of class 1 of the refitted model on the holdout (cell 23).

The author seeds neither the search nor the booster: the search draws its three
combinations from numpy's global generator, so the original differs from run to run
(decision 01.11 (a)); here both take the model seed (XGBClassifier's own default is 0,
and with subsample and colsample at 1 its seed changes nothing). XGBClassifier's n_jobs
→ CES_N_JOBS (threads; the trees do not depend on it); verbose 1 of the search dropped
(logging). sklearn.grid_search is gone from scikit-learn 1.9: model_selection's
RandomizedSearchCV with cv=3 written out (its default is now 5) averages the folds
unweighted, where iid=True of the author's version weighted them by fold size (folds
differ by at most one row); today's xgboost grows trees by histogram and estimates
base_score, where the author's grew them exactly from 0.5 — version drift (20.10/7).
The author's submission holds labels at 0.5 (`random_search.predict`, cell 23); the
adapter keeps the probability, from which the metric and the labels at the class share
come (20.10/5). Not carried over: the shape, head, info and describe printouts (cells
2–6, 19), the printouts of the search (cell 22), the submission file (cells 24–25).
No MODEL_PARAMS: the booster's settings are the search's grid.

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
ROC AUC, predictions are labels at the training part's class share (20.10/5).

Data: the competition's training frame as check-data built it (E65, 100 000 rows of
train.csv), cached as <data_dir>/frame.parquet on first load.
"""

import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import RandomizedSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "gustavodemari/homesite-home-insurance"
COMPETITION = "homesite-quote-conversion"
TASK = "binary"
TARGET = "QuoteConversion_Flag"
METRIC = "roc_auc"
MSS_COLUMNS = ("SalesField8", "SalesField5", "Field7")  # 20.10/4
SPLIT_SEED = kaggle.SPLIT_SEED
HALF_SEED = 42

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))
PARAMS = {
    "learning_rate": [0.1, 0.001],
    "max_depth": [3, 6],
    "n_estimators": [100, 200, 300],
    "objective": ["binary:logistic"],
}


def _null_cols(part: pd.DataFrame) -> list[str]:
    nulls = part.isnull().sum()
    return list(nulls[nulls > 0].index)


def _dates(part: pd.DataFrame) -> pd.DataFrame:
    date = pd.to_datetime(part['Original_Quote_Date'])
    part['Original_Quote_Date_year'] = date.dt.year
    part['Original_Quote_Date_month'] = date.dt.month
    part['Original_Quote_Date_weekday'] = date.dt.weekday
    return part.drop('Original_Quote_Date', axis=1)


class AuthorFeatures(BaseEstimator, TransformerMixin):
    """Cells 7, 9–18 over every row: the half, the rest of the training part, the holdout."""

    def __init__(self, fit_part: int = 0, first_part: int = 0) -> None:
        self.fit_part = fit_part
        self.first_part = first_part

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorFeatures":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.astype({c: object for c in X.columns if pd.api.types.is_string_dtype(X[c])})
        X = X.drop(columns=['QuoteNumber'])
        cut = self.first_part or len(X)
        half = self.fit_part or cut
        train, test = X.iloc[:cut], X.iloc[cut:].copy()
        X_train = X.iloc[:half].copy()
        text = [c for c in train.columns if train[c].dtype == 'object' and c != 'Original_Quote_Date']
        train_null_cols = _null_cols(X_train)
        X_train[train_null_cols] = X_train[train_null_cols].fillna(train[train_null_cols].mode().iloc[0])
        X_train = _dates(X_train)
        if len(test):
            test_null_cols = _null_cols(test)
            test[test_null_cols] = test[test_null_cols].fillna(test[test_null_cols].mode().iloc[0])
            test = _dates(test)
        for c in text:
            lbl = LabelEncoder()
            lbl.fit(np.unique(list(X_train[c].values) + list(test[c].values)))
            X_train[c] = lbl.transform(list(X_train[c].values))
            if len(test):
                test[c] = lbl.transform(list(test[c].values))
        return pd.concat([X_train, test[X_train.columns]]) if len(test) else X_train


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    booster = xgb.XGBClassifier(n_jobs=N_JOBS, random_state=0)
    search = RandomizedSearchCV(estimator=booster, param_distributions=PARAMS, scoring='roc_auc',
                                refit=True, n_iter=3, cv=3, random_state=0)
    return Pipeline([("features", AuthorFeatures()), ("model", search)])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    train, held = frame.loc[~test], frame.loc[test]
    y = train[TARGET].to_numpy()
    half, rest = train_test_split(np.arange(len(train)), test_size=0.5, stratify=y,
                                  random_state=HALF_SEED)
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    if "features" in pipeline.named_steps:
        pipeline.set_params(features__fit_part=len(half), features__first_part=len(train))
    prepare, model = pipeline[:-1], pipeline.steps[-1][1]
    rows = pd.concat([train.iloc[half], train.iloc[rest], held]).drop(columns=[TARGET])
    features = prepare.fit_transform(rows)
    model.fit(features.iloc[:len(half)].values, y[half])
    probabilities = model.predict_proba(features.iloc[len(half):].values)[:, 1]
    metric = roc_auc_score(held[TARGET], probabilities)
    labels = kaggle.labels_at_share(probabilities, float(train[TARGET].mean()))
    return RunResult(float(metric), held.index.to_numpy(), np.asarray(labels))
