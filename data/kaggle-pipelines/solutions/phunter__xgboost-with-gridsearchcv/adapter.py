"""CES adapter: Kaggle kernel phunter/xgboost-with-gridsearchcv (E70, 05.11.2026).

homesite-quote-conversion: whether a quote is bought. The script's model re-expressed as
a scikit-learn Pipeline; the script is not executed. Line numbers are those of
original/xgboost-with-gridsearchcv.py.

  features — QuoteNumber dropped (lines 22–23); Original_Quote_Date parsed and replaced
             by Year, Month (from the date's text) and weekday, appended last (26–41);
             gaps filled with -999 (44–45); every text column label encoded with codes
             fitted on the training and test values together (51–57). As in the author's
             train/test pair, it is fitted on the training part and the holdout at once.
             Column order is the author's: the table's own order, the three date
             columns at the end (47), which colsample_bytree draws from.
  model    — GridSearchCV over the author's one-point grid of XGBClassifier (59–86):
             binary:logistic, learning_rate 0.05, max_depth 6, min_child_weight 11,
             subsample 0.8, colsample_bytree 0.7, 5 trees, missing -999, seed 1337 (the
             run's seed here), nthread 4 (CES_N_JOBS); ROC AUC over a shuffled stratified
             5-fold split, refit on all training rows. The one grid point makes the
             search pick it whatever the folds give; the folds only print a score.
             predict_proba[:, 1] is the submission (94–98). The search runs its folds
             on one job (the author's n_jobs=5 times nthread 4 would take 20 threads);
             the booster keeps its threads.

Not carried over: the printed feature list and grid score (48, 89–92), the submission file;
train_test_split is imported (13) but never called.

The author's fold shuffle is unseeded; here it takes the run's seed (01.11 a). It does not
reach the submission: the grid has one point and the refit uses every training row. The
booster's seed is the author's 1337 at the author's run (compare.py seed 1337).

Behaviour on today's libraries (20.10/7), the same as the E71 check gives the original:
text columns are object columns, as pandas read them in 2015, so the author's dtype test
picks them and -999 fills their gaps; sklearn.cross_validation and sklearn.grid_search
are sklearn.model_selection; grid_scores_ is cv_results_.

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric ROC
AUC, predictions are labels at the training part's class share (20.10/5).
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
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "phunter/xgboost-with-gridsearchcv"
COMPETITION = "homesite-quote-conversion"
TASK = "binary"
TARGET = "QuoteConversion_Flag"
METRIC = "roc_auc"
MSS_COLUMNS = ("SalesField8", "SalesField5", "Field7")  # 20.10/4
# The booster's settings live in the one-point grid inside the wrapper; mpfi moves them by name (PPS).
MODEL_PARAMS = ("max_depth", "min_child_weight")
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))


def _is_text(column: pd.Series) -> bool:
    return column.dtype == object or pd.api.types.is_string_dtype(column)


class AuthorFeatures(BaseEstimator, TransformerMixin):
    """Lines 22–57 over every row at once, as the author's train and test together."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorFeatures":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.astype({c: object for c in X.columns if _is_text(X[c])})
        df = df.drop('QuoteNumber', axis=1)
        df['Date'] = pd.to_datetime(pd.Series(df['Original_Quote_Date']))
        df = df.drop('Original_Quote_Date', axis=1)
        df['Year'] = df['Date'].apply(lambda x: int(str(x)[:4]))
        df['Month'] = df['Date'].apply(lambda x: int(str(x)[5:7]))
        df['weekday'] = df['Date'].dt.dayofweek
        df = df.drop('Date', axis=1)
        df = df.fillna(-999)
        for f in df.columns:
            if df[f].dtype == 'object':
                lbl = preprocessing.LabelEncoder()
                lbl.fit(list(df[f].values))
                df[f] = lbl.transform(list(df[f].values))
        return df


class GridSearchedXGB(ClassifierMixin, BaseEstimator):
    """Lines 59–86: the author's GridSearchCV, built and fitted inside fit."""

    def __init__(self, max_depth: int = 6, min_child_weight: int = 11,
                 random_state: int = 1337) -> None:
        self.max_depth = max_depth
        self.min_child_weight = min_child_weight
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y: Any) -> "GridSearchedXGB":
        self.classes_ = np.unique(y)
        parameters = {'nthread': [N_JOBS],
                      'objective': ['binary:logistic'],
                      'learning_rate': [0.05],
                      'max_depth': [self.max_depth],
                      'min_child_weight': [self.min_child_weight],
                      'silent': [1],
                      'subsample': [0.8],
                      'colsample_bytree': [0.7],
                      'n_estimators': [5],
                      'missing': [-999],
                      'seed': [self.random_state]}
        self.search_ = GridSearchCV(
            xgb.XGBClassifier(), parameters, n_jobs=1,
            cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=self.random_state),
            scoring='roc_auc', verbose=0, refit=True,
        )
        self.search_.fit(X, y)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return self.search_.predict_proba(X)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.search_.predict(X)


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    return Pipeline([("features", AuthorFeatures()), ("model", GridSearchedXGB())])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    train, held = frame.loc[~test], frame.loc[test]
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    prepare, model = pipeline[:-1], pipeline.steps[-1][1]
    features = prepare.fit_transform(pd.concat([train, held]).drop(columns=[TARGET]))
    model.fit(features.iloc[:len(train)], train[TARGET])
    probabilities = model.predict_proba(features.iloc[len(train):])[:, 1]
    metric = roc_auc_score(held[TARGET], probabilities)
    labels = kaggle.labels_at_share(probabilities, float(train[TARGET].mean()))
    return RunResult(float(metric), held.index.to_numpy(), labels)
