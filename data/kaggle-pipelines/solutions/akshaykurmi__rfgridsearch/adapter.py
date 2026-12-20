"""CES adapter: Kaggle kernel akshaykurmi/rfgridsearch (E70, 01.11.2026).

homesite-quote-conversion: whether a quoted customer buys the insurance plan. The
script's grid search over a random forest re-expressed as a scikit-learn Pipeline; the
script is not executed. Line numbers are those of rfgridsearch.py.

  features — the author's preparation, kept as written (convert_features, fill_missing,
             drop_and_scale; lines 9–94): year, month and day of Original_Quote_Date
             appended as integers (lines 14–25); every other text column of the training
             part label encoded over the sorted union of the training and test values,
             after a column with at most three distinct training values (NaN counted)
             has its NaN and ' ' replaced by 'Q' in both parts (lines 27–43);
             PropertyField29 NaN → 0.5, PersonalField84 NaN → 0 (lines 61–65); columns
             constant on the training part, QuoteNumber and Original_Quote_Date dropped
             (lines 71–88); each part scaled by its own maximum absolute value
             (maxabs_scale, lines 91–92). Like the author's train/test pair, it is
             fitted on every row at once: the training part first, the holdout after
             (`first_part` rows); the union of codes and the scaling of the holdout by
             its own maxima are the author's and kept.
  model    — GridSearchCV over RandomForestClassifier: n_estimators 50/100/200,
             max_features 3/6/9, min_samples_leaf 20/40/60, class_weight balanced, ROC
             AUC on unshuffled 3-fold stratified CV (cv=3, iid=False = the plain mean of
             the folds), refitted on the whole training part with the best triple
             (lines 114–122). The values the author's grid fixes to one (n_jobs,
             class_weight) stay in the grid.

The author seeds nothing: the forests draw from numpy's global generator, so the
original differs from run to run; here they take the model seed, so that a repeat with
the same seed is identical. n_jobs -1 → CES_N_JOBS (threads; the trees do not depend on
it); verbose 2 of the forest and the search dropped (logging). sklearn.grid_search and
its `iid` are gone from scikit-learn 1.9: model_selection.GridSearchCV averages folds
unweighted, as iid=False did (20.10/7). Not carried over: the progress prints, the
training-set score printout (line 123), the label submission (lines 125, 131–134).
No MODEL_PARAMS: the forest's own numeric settings outside the grid are at their
boundaries (min_samples_split 2, the rest 0 or None), nothing PPS could scale.

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
ROC AUC, predictions are labels at the training part's class share (20.10/5).

Data: the competition's training frame as check-data built it (E65, 100 000 rows of
train.csv), cached as <data_dir>/frame.parquet on first load.
"""

import os
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, maxabs_scale

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "akshaykurmi/rfgridsearch"
COMPETITION = "homesite-quote-conversion"
TASK = "binary"
TARGET = "QuoteConversion_Flag"
METRIC = "roc_auc"
MSS_COLUMNS = ("SalesField8", "SalesField5", "Field7")  # 20.10/4
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))
GRID = {'n_estimators': [50, 100, 200],
        'max_features': [3, 6, 9],
        'min_samples_leaf': [20, 40, 60],
        'n_jobs': [N_JOBS], 'class_weight': ['balanced']}


def _process_date(date: str, grpno: int) -> int:
    match = re.match(r"^(\d+)-(\d+)-(\d+)$", date)
    assert match is not None
    return int(match.group(grpno))


def _convert_features(train: pd.DataFrame, test: pd.DataFrame) -> None:
    fields = [c for c in train.columns if train[c].dtype == object]
    for part in (train, test):
        part['Original_Quote_Year'] = [_process_date(x, 1) for x in part[fields[0]]]
        part['Original_Quote_Month'] = [_process_date(x, 2) for x in part[fields[0]]]
        part['Original_Quote_Day'] = [_process_date(x, 3) for x in part[fields[0]]]
    for x in fields[1:]:
        if len(train[x].unique()) <= 3:
            for part in (train, test):
                part[x] = part[x].where(pd.notnull(part[x]), 'Q')
                part[x] = part[x].where(part[x] != ' ', 'Q')
        values = sorted(set(train[x].unique()) | set(test[x].unique()))
        le = LabelEncoder().fit(values)
        train[x] = le.transform(train[x])
        test[x] = le.transform(test[x])


def _fill_missing(train: pd.DataFrame, test: pd.DataFrame) -> None:
    for part in (train, test):
        part['PropertyField29'] = part['PropertyField29'].fillna(0.5)
        part['PersonalField84'] = part['PersonalField84'].fillna(0)


def _drop(train: pd.DataFrame, test: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    nunique = train.apply(pd.Series.nunique)
    const_cols = list(nunique.index[nunique == 1])
    useless = const_cols + ['QuoteNumber', 'Original_Quote_Date']
    return train.drop(columns=useless), test.drop(columns=useless)


def _scaled(part: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(maxabs_scale(part), index=part.index, columns=part.columns)


class AuthorFeatures(BaseEstimator, TransformerMixin):
    """Lines 9–94 over every row; the training part decides what the author lets it decide."""

    def __init__(self, first_part: int = 0) -> None:
        self.first_part = first_part

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorFeatures":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.astype({c: object for c in X.columns if pd.api.types.is_string_dtype(X[c])})
        cut = self.first_part or len(X)
        train, test = X.iloc[:cut].copy(), X.iloc[cut:].copy()
        _convert_features(train, test)
        _fill_missing(train, test)
        train, test = _drop(train, test)
        parts = [_scaled(train)] + ([_scaled(test)] if len(test) else [])
        return pd.concat(parts)


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    forest = RandomForestClassifier(random_state=0)
    search = GridSearchCV(forest, GRID, scoring='roc_auc', cv=3)
    return Pipeline([("features", AuthorFeatures()), ("model", search)])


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
    return RunResult(float(metric), held.index.to_numpy(), np.asarray(labels))
