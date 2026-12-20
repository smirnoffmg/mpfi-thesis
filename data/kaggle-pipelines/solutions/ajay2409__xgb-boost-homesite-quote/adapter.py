"""CES adapter: Kaggle kernel ajay2409/xgb-boost-homesite-quote (E70, 05.11.2026).

homesite-quote-conversion: whether a quoted customer buys the home insurance policy.
The notebook's model re-expressed as a scikit-learn Pipeline; the notebook is not
executed. Cell numbers are those of xgb-boost-homesite-quote.ipynb.

  features — QuoteNumber dropped (cell 5); Original_Quote_Date parsed and replaced by
             year, month (from the date's text) and day of the week (cells 6–10); every
             gap filled with -1 (cell 11); each text column label encoded with a
             LabelEncoder fitted on the training and test values together (cell 12), so
             the step sees every row at once: the training part first, the holdout after
             (`first_part` rows). Text columns are object columns, as pandas read them
             when the notebook was written, so the -1 of a gap becomes the text "-1" and
             a class of its own, as in the author's LabelEncoder.
  model    — XGBClassifier(max_depth 9, learning_rate 0.026, subsample 0.8,
             colsample_bytree 0.75) with the library's 100 trees (cell 13: the author
             writes `n_estimator=100`, a misspelling xgboost ignores, as it ignores
             `silent`; 100 is the default either way), fitted on all training rows; the
             submission is predict_proba of the test rows (cell 14).

The notebook follows the script abhishek/xgboost-benchmark-1 line by line, hyperparameters
included (that script writes n_estimators=600; the misspelling here leaves 100).
The author sets no xgboost seed (the library default seed 0); here the run's model seed.
`eval_metric="auc"` in `fit` has no evaluation set to score and changes nothing; xgboost
3 takes it on the estimator (20.10/7). `nthread=-1` becomes CES_N_JOBS threads.

Not carried over: the input listing (cell 0), `train.head()` (cell 3) and the submission
file (cell 14); matplotlib and train_test_split are imported but never used (cell 1).

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
ROC AUC, predictions are labels at the training part's class share (20.10/5).
"""

import os
from pathlib import Path
from typing import Any

import pandas as pd
import xgboost as xgb
from sklearn import preprocessing
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "ajay2409/xgb-boost-homesite-quote"
COMPETITION = "homesite-quote-conversion"
TASK = "binary"
TARGET = "QuoteConversion_Flag"
METRIC = "roc_auc"
MSS_COLUMNS = ("SalesField8", "SalesField5", "Field7")  # 20.10/4
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))


def _dates(df: pd.DataFrame) -> pd.DataFrame:
    df = df.drop(['QuoteNumber'], axis=1)
    df['date'] = pd.to_datetime(pd.Series(df['Original_Quote_Date']))
    df = df.drop(['Original_Quote_Date'], axis=1)
    df['year'] = df['date'].apply(lambda x: int(str(x)[:4]))
    df['month'] = df['date'].apply(lambda x: int(str(x)[5:7]))
    df['day'] = df['date'].dt.dayofweek
    return df.drop('date', axis=1).fillna(-1)


class AuthorFeatures(BaseEstimator, TransformerMixin):
    """Cells 5–12 over every row; the label codes are fitted on both parts together."""

    def __init__(self, first_part: int = 0) -> None:
        self.first_part = first_part

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorFeatures":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.astype({c: object for c in X.columns if pd.api.types.is_string_dtype(X[c])})
        cut = self.first_part or len(X)
        train, test = _dates(X.iloc[:cut].copy()), _dates(X.iloc[cut:].copy())
        for f in train.columns:
            if train[f].dtype == 'object':
                lbl = preprocessing.LabelEncoder()
                lbl.fit(list(train[f].values) + list(test[f].values))
                train[f] = lbl.transform(list(train[f].values))
                if len(test):
                    test[f] = lbl.transform(list(test[f].values))
        return pd.concat([train, test]) if len(test) else train


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    model = xgb.XGBClassifier(max_depth=9, learning_rate=0.026, subsample=0.8,
                              colsample_bytree=0.75, n_jobs=N_JOBS, random_state=0)
    return Pipeline([("features", AuthorFeatures()), ("model", model)])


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
