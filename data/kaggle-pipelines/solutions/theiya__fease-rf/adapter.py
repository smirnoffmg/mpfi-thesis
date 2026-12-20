"""CES adapter: Kaggle kernel theiya/fease-rf (E70, 05.11.2026).

homesite-quote-conversion: whether a quote turns into a purchase. The notebook's model
re-expressed for the CES runner; the notebook is not executed. It has one code cell
(cell 0 of fease-rf.ipynb); line numbers are those of that cell.

  sample   — 130000 rows of the training part drawn with replacement by numpy's global
             generator, unseeded in the notebook (lines 209–210); seeded here with the
             model seed (01.11 a), the same draw as np.random.seed(seed) before the
             author's np.random.choice.
  features — the author's code, kept as written (lines 213–250): Original_Quote_Date
             parsed, Year and Month taken from its text (int(str(x)[:4]), int(str(x)[5:7]))
             and weekday added, the date dropped, gaps filled with -1 in each part apart,
             the 185 columns of the hand-typed list `names` (lines 7–193) kept, text
             columns label encoded on the sampled training rows and the holdout together.
             Like the author's train/test pair, it runs on the sampled training rows and the
             holdout at once (`first_part` rows of the first). Text columns are object
             columns, as the author's pandas read them (pandas 3 reads them as `str`, which
             the `dtype == 'object'` test of line 245 skips).
  model    — xgb.train with {"objective": "binary:logistic"} and every other setting at
             its default, 20 rounds (lines 258–262); xgboost's default seed is replaced by
             the run seed, threads capped at CES_N_JOBS.

The kernel is titled "fease_RF" and imports RandomForestClassifier, ExtraTreesClassifier,
train_test_split and cross_val_score, but none is used; the submission is the XGBoost
model (21.10/1: what the code submits). Not carried over: the submission file (lines
264–267), the print of the encoded column names (line 246).

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
ROC AUC, predictions are labels at the training part's class share (20.10/5).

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

NAME = "theiya/fease-rf"
COMPETITION = "homesite-quote-conversion"
TASK = "binary"
TARGET = "QuoteConversion_Flag"
METRIC = "roc_auc"
MSS_COLUMNS = ("SalesField8", "SalesField5", "Field7")  # 20.10/4
MODEL_PARAMS = ("model__num_round",)
SPLIT_SEED = kaggle.SPLIT_SEED
N_SAMPLE = 130000

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))

NAMES = [
    'Field6', 'Field7', 'Field8', 'Field10', 'CoverageField2A', 'CoverageField2B',
    'CoverageField3A', 'CoverageField4B', 'CoverageField5A', 'CoverageField5B',
    'CoverageField6A', 'CoverageField6B', 'CoverageField8', 'CoverageField11A',
    'CoverageField11B', 'SalesField1A', 'SalesField1B', 'SalesField2A', 'SalesField2B',
    'SalesField3', 'SalesField4', 'SalesField6', 'SalesField7', 'SalesField8', 'SalesField9',
    'SalesField10', 'SalesField12', 'SalesField13', 'SalesField14', 'SalesField15',
    'PersonalField1', 'PersonalField2', 'PersonalField4B', 'PersonalField5', 'PersonalField6',
    'PersonalField7', 'PersonalField8', 'PersonalField9', 'PersonalField10A',
    'PersonalField10B', 'PersonalField11', 'PersonalField12', 'PersonalField13',
    'PersonalField15', 'PersonalField16', 'PersonalField17', 'PersonalField18',
    'PersonalField19', 'PersonalField22', 'PersonalField23', 'PersonalField25',
    'PersonalField27', 'PersonalField29', 'PersonalField33', 'PersonalField34',
    'PersonalField36', 'PersonalField37', 'PersonalField38', 'PersonalField39',
    'PersonalField40', 'PersonalField41', 'PersonalField42', 'PersonalField47',
    'PersonalField48', 'PersonalField49', 'PersonalField50', 'PersonalField51',
    'PersonalField52', 'PersonalField53', 'PersonalField56', 'PersonalField57',
    'PersonalField59', 'PersonalField60', 'PersonalField62', 'PersonalField63',
    'PersonalField64', 'PersonalField66', 'PersonalField69', 'PersonalField70',
    'PersonalField71', 'PersonalField74', 'PersonalField75', 'PersonalField77',
    'PersonalField81', 'PersonalField82', 'PersonalField83', 'PersonalField84',
    'PropertyField1A', 'PropertyField1B', 'PropertyField2A', 'PropertyField2B',
    'PropertyField3', 'PropertyField4', 'PropertyField6', 'PropertyField7', 'PropertyField8',
    'PropertyField9', 'PropertyField10', 'PropertyField11B', 'PropertyField12',
    'PropertyField13', 'PropertyField14', 'PropertyField15', 'PropertyField16B',
    'PropertyField18', 'PropertyField19', 'PropertyField20', 'PropertyField21B',
    'PropertyField22', 'PropertyField23', 'PropertyField24B', 'PropertyField25',
    'PropertyField26A', 'PropertyField26B', 'PropertyField27', 'PropertyField28',
    'PropertyField29', 'PropertyField30', 'PropertyField31', 'PropertyField32',
    'PropertyField33', 'PropertyField34', 'PropertyField35', 'PropertyField36',
    'PropertyField37', 'PropertyField38', 'PropertyField39A', 'GeographicField1A',
    'GeographicField2B', 'GeographicField4A', 'GeographicField4B', 'GeographicField5A',
    'GeographicField6A', 'GeographicField8A', 'GeographicField11A', 'GeographicField13B',
    'GeographicField15A', 'GeographicField16B', 'GeographicField17A', 'GeographicField17B',
    'GeographicField18A', 'GeographicField20B', 'GeographicField21B', 'GeographicField22A',
    'GeographicField22B', 'GeographicField23A', 'GeographicField23B', 'GeographicField24A',
    'GeographicField26A', 'GeographicField27A', 'GeographicField29B', 'GeographicField30B',
    'GeographicField32A', 'GeographicField33B', 'GeographicField36B', 'GeographicField37B',
    'GeographicField38A', 'GeographicField39B', 'GeographicField41A', 'GeographicField41B',
    'GeographicField42B', 'GeographicField43A', 'GeographicField44A', 'GeographicField45A',
    'GeographicField45B', 'GeographicField46B', 'GeographicField48A', 'GeographicField48B',
    'GeographicField50B', 'GeographicField52B', 'GeographicField53B', 'GeographicField54B',
    'GeographicField55B', 'GeographicField56A', 'GeographicField59A', 'GeographicField59B',
    'GeographicField60A', 'GeographicField60B', 'GeographicField61A', 'GeographicField61B',
    'GeographicField62A', 'GeographicField62B', 'GeographicField63', 'Year', 'Month',
]


def _dates(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df['Date'] = pd.to_datetime(pd.Series(df['Original_Quote_Date']))
    df = df.drop('Original_Quote_Date', axis=1)
    df['Year'] = df['Date'].apply(lambda x: int(str(x)[:4]))
    df['Month'] = df['Date'].apply(lambda x: int(str(x)[5:7]))
    df['weekday'] = df['Date'].dt.dayofweek
    df = df.drop('Date', axis=1)
    return df.fillna(-1)


class AuthorFeatures(BaseEstimator, TransformerMixin):
    """Lines 200–234 on the sampled training rows (the first `first_part`) and the holdout."""

    def __init__(self, first_part: int = 0) -> None:
        self.first_part = first_part

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorFeatures":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.astype({c: object for c in X.columns if pd.api.types.is_string_dtype(X[c])})
        train = pd.DataFrame(_dates(X.iloc[:self.first_part]), columns=NAMES)
        test = pd.DataFrame(_dates(X.iloc[self.first_part:]), columns=NAMES)
        for f in train.columns:
            if train[f].dtype == 'object':
                lbl = preprocessing.LabelEncoder()
                lbl.fit(list(train[f].values) + list(test[f].values))
                train[f] = lbl.transform(list(train[f].values))
                test[f] = lbl.transform(list(test[f].values))
        return pd.concat([train, test])


class XGBTrain(ClassifierMixin, BaseEstimator):
    """Lines 238–243: xgb.train with the default parameters of a binary logistic booster."""

    def __init__(self, num_round: int = 20, random_state: int = 0) -> None:
        self.num_round = num_round
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y: Any) -> "XGBTrain":
        self.classes_ = np.unique(y)
        params = {"objective": "binary:logistic", "seed": self.random_state, "nthread": N_JOBS}
        self.booster_ = xgb.train(params, xgb.DMatrix(X, np.asarray(y)), self.num_round)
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
    return Pipeline([("features", AuthorFeatures()), ("model", XGBTrain())])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    train, held = frame.loc[~test], frame.loc[test]
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    rows = np.random.RandomState(model_seed).choice(len(train), N_SAMPLE)
    sample = train.iloc[rows]
    pipeline.set_params(features__first_part=len(sample))
    prepare, model = pipeline[:-1], pipeline.steps[-1][1]
    features = prepare.fit_transform(pd.concat([sample, held]).drop(columns=[TARGET]))
    model.fit(features.iloc[:len(sample)], sample[TARGET].to_numpy())
    probabilities = model.predict_proba(features.iloc[len(sample):])[:, 1]
    metric = roc_auc_score(held[TARGET], probabilities)
    labels = kaggle.labels_at_share(probabilities, float(train[TARGET].mean()))
    return RunResult(float(metric), held.index.to_numpy(), labels)
