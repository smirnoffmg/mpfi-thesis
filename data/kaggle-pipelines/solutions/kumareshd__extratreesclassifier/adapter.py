"""CES adapter: Kaggle kernel kumareshd/extratreesclassifier (E70, 01.11.2026).

homesite-quote-conversion: whether a quoted customer buys the insurance plan. The
script's model re-expressed as a scikit-learn Pipeline; the script is not executed.
Line numbers are those of extratreesclassifier.py.

  sample   — 40 000 rows of the training part drawn with replacement
             (np.random.choice over its index, lines 15–16); the rest of the training
             part is not used.
  features — the author's preparation, kept as written (lines 21–60): year, month and
             weekday of Original_Quote_Date appended as integers and the date dropped
             (lines 21–38); every gap filled with -1 (lines 42–43); every text column
             label encoded over the values of the sample and the holdout together
             (lines 47–53, the author's train and test); QuoteNumber dropped (lines
             57–58); the first 299 columns kept, which are all of them (line 60). Like the
             author's train/test pair, it is fitted on the sample and the holdout at once.
  model    — svm.SVC: RBF kernel, C 1, gamma 'auto' (1 / number of features), max_iter
             1000, tol 0.001, probability=True (Platt scaling on libsvm's internal CV),
             random_state 0, cache_size 16000 (lines 72–77), fitted on 90 % of the
             sample: train_test_split(test_size=0.1, random_state=0) of line 61 leaves a
             tenth out, which the author never uses. Features are not scaled, as in the
             script.

The kernel is titled ExtraTreesClassifier, but the forest and the gradient boosting are
commented out (lines 63–70); the SVC is the only model that is fitted and submitted, so
it is what is carried over (21.10/1). The author seeds the row sample nowhere: it draws
from numpy's global generator, so the original differs from run to run; here it takes
the model seed (`sample__random_state`), as does the SVC (`random_state=0` of the
author for seed 0), so that a repeat with the same seed is identical; the split of
line 61 keeps the author's fixed 0.

Behaviour on today's libraries (20.10/7), the same as the E71 check gives the original:
strings are object columns, as pandas read them in 2015; a Y/N column with gaps holds
-1 next to strings after line 42; LabelEncoder gets them as a list, which numpy turns
into strings ('-1' before 'N' and 'Y'), so the line is kept as written;
decision_function_shape None is no longer accepted
and is 'ovr' (a binary SVC has one decision function either way); verbose of the SVC
dropped (logging). Not carried over: the unused imports and cross_val_score (lines
1–8), the column-name prints (line 49), the submission file (lines 81–83).

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
ROC AUC, predictions are labels at the training part's class share (20.10/5).

Data: the competition's training frame as check-data built it (E65, 100 000 rows of
train.csv), cached as <data_dir>/frame.parquet on first load.
"""

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn import preprocessing, svm
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin, clone
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "kumareshd/extratreesclassifier"
COMPETITION = "homesite-quote-conversion"
TASK = "binary"
TARGET = "QuoteConversion_Flag"
METRIC = "roc_auc"
MSS_COLUMNS = ("SalesField8", "SalesField5", "Field7")  # 20.10/4
MODEL_PARAMS = ("model__estimator__C", "model__estimator__max_iter")
SPLIT_SEED = kaggle.SPLIT_SEED


class BootstrapRows(BaseEstimator, TransformerMixin):
    """Lines 15–16: the rows the author trains on; `run` draws them, the step passes X on."""

    def __init__(self, n_rows: int = 40000, random_state: int = 0) -> None:
        self.n_rows = n_rows
        self.random_state = random_state

    def draw(self, index: np.ndarray) -> np.ndarray:
        return np.random.RandomState(self.random_state).choice(index, self.n_rows)

    def fit(self, X: pd.DataFrame, y: Any = None) -> "BootstrapRows":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return X


class AuthorFeatures(BaseEstimator, TransformerMixin):
    """Lines 21–60 over the sample and the holdout together."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorFeatures":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.astype({c: object for c in X.columns if pd.api.types.is_string_dtype(X[c])})
        df['Date'] = pd.to_datetime(pd.Series(df['Original_Quote_Date']))
        df = df.drop('Original_Quote_Date', axis=1)
        df['Year'] = df['Date'].apply(lambda x: int(str(x)[:4]))
        df['Month'] = df['Date'].apply(lambda x: int(str(x)[5:7]))
        df['weekday'] = df['Date'].dt.dayofweek
        df = df.drop('Date', axis=1)
        df = df.fillna(-1)
        for f in df.columns:
            if df[f].dtype == 'object':
                values = list(df[f].values)
                df[f] = preprocessing.LabelEncoder().fit(values).transform(values)
        df = df.drop('QuoteNumber', axis=1)
        return df.iloc[:, 0:299]


class TenthLeftOut(ClassifierMixin, BaseEstimator):
    """Line 61: the model is fitted on 90 % of the rows it is given."""

    def __init__(self, estimator: Any = None, test_size: float = 0.1, split_seed: int = 0) -> None:
        self.estimator = estimator
        self.test_size = test_size
        self.split_seed = split_seed

    def fit(self, X: pd.DataFrame, y: Any) -> "TenthLeftOut":
        X_train, _, y_train, _ = train_test_split(
            X, y, test_size=self.test_size, random_state=self.split_seed
        )
        self.estimator_ = clone(self.estimator).fit(X_train, y_train)
        self.classes_ = self.estimator_.classes_
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return self.estimator_.predict_proba(X)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.estimator_.predict(X)


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    model = svm.SVC(C=1.0, cache_size=16000, class_weight=None, coef0=0.0,
                    decision_function_shape='ovr', degree=3, gamma='auto', kernel='rbf',
                    max_iter=1000, probability=True, random_state=0, shrinking=True,
                    tol=0.001)
    return Pipeline([("sample", BootstrapRows()), ("features", AuthorFeatures()),
                     ("model", TenthLeftOut(model))])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    train, held = frame.loc[~test], frame.loc[test]
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    if "sample" in pipeline.named_steps:
        train = train.loc[pipeline.named_steps["sample"].draw(train.index.to_numpy())]
    prepare, model = pipeline[:-1], pipeline.steps[-1][1]
    features = prepare.fit_transform(pd.concat([train, held]).drop(columns=[TARGET]))
    model.fit(features.iloc[:len(train)], train[TARGET].to_numpy())
    probabilities = model.predict_proba(features.iloc[len(train):])[:, 1]
    metric = roc_auc_score(held[TARGET], probabilities)
    share = float(frame.loc[~test, TARGET].mean())
    labels = kaggle.labels_at_share(probabilities, share)
    return RunResult(float(metric), held.index.to_numpy(), np.asarray(labels))
