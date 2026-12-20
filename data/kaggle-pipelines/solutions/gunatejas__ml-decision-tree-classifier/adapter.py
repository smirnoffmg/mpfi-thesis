"""CES adapter: Kaggle kernel gunatejas/ml-decision-tree-classifier (E70, 03.11.2026).

loan-default-prediction: the loss on a loan, 0–100, scored by MAE. The author turns the
loss into default yes/no (cell 6) and submits the decision tree's predicted class as the
loss (cells 17–19). The notebook's model re-expressed as a scikit-learn Pipeline; the
notebook is not executed. Cell numbers are those of ml-decision-tree-classifier.ipynb
(0-based, every cell is code).

  impute   — every numeric column with gaps filled with its mean over the table being
             filled (cells 2 and 3): the training part's means in fit, the test table's
             own means in prediction, as the author fills the test table on its own.
             The `<col>_ismissing` flags the author adds there never reach the model:
             cell 4 cuts them from train by position (columns 771 on, exactly the flags,
             since train has 771 columns), and the test's survivor (`f7_ismissing`) is
             bool and falls at cell 7; so they are not built here.
  select   — on the rows given to fit (cells 5, 7): of every pair of numeric columns with
             absolute Pearson correlation above 0.95 the later one is dropped (upper
             triangle over the numeric columns, id included, in table order), then the
             float64 columns of what is left are the features. The author's matrix also
             holds `loss`, the last column; in the upper triangle it can only drop
             columns after it, and there are none, so leaving it out changes nothing.
             In prediction the test table gives the same columns (cell 8, see below).
  model    — default yes/no as loss != 0 (cell 6; the author's replace loop), the
             train_test_split(test_size=0.15, random_state=15) of the rows given (cell 11)
             and DecisionTreeClassifier() fitted on its 85 % (cells 12–13); the predicted
             class is the submission (cells 18–19).

The author leaves the tree unseeded (cell 12); here it takes the model seed, and the
original is run with random_state 0 (author run) and 1 (01.11 (a)). The split seed 15 is
the author's and stays fixed.

On our holdout (02.11 (e)): cell 8 drops `f5` from the test's float64 columns. On
Kaggle's test f5 had gaps and was float; on the shared holdout it has none, read_csv
makes it int64, it is not among the float64 columns, and `drop('f5')` raises KeyError.
The same minimal patch on both sides: the original drops it with errors='ignore'; here
the test rows are given the training features, which are then exactly the test's
float64 columns (f5 is int64 in the training part and never a feature).
On today's libraries (20.10/7): `train.corr()` takes numeric_only=True (pandas 2+ no
longer skips the text columns of huge integers itself), `np.bool` is `bool`.

Not transferred: the walk through the input folder (cell 0), accuracy on the author's
15 % (cells 14–16, a report; the tree is fitted before it), the bare predict of cell 18,
the submission file (cells 17, 19), dropna of cell 9 (no gaps are left after the fill).

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`, regression,
not stratified), metric MAE of the submitted 0/1 class against the loss; predictions are
those 0/1 classes, as the author submits them, not labels at the class share (20.10/5).

Data: the competition's training frame as check-data built it (E65), cached as
<data_dir>/frame.parquet on first load; its columns of integers too large for int64 are
kept as text.
"""

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "gunatejas/ml-decision-tree-classifier"
COMPETITION = "loan-default-prediction"
TASK = "regression"
TARGET = "loss"
METRIC = "mae"
MSS_COLUMNS = ("f465", "f530", "f658")  # 20.10/4
# The tree lives inside the wrapper; mpfi moves its settings by name (PPS).
MODEL_PARAMS = ("model__min_samples_split", "model__min_samples_leaf")
SPLIT_SEED = kaggle.SPLIT_SEED
AUTHOR_SPLIT_SEED = 15


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    # Integers past 2**64 (f137, f138, …) are read as Python ints, which parquet cannot
    # hold; they are kept as their text, which is what they are to this pipeline.
    for column in frame.columns[frame.dtypes == object]:
        frame[column] = frame[column].map(lambda v: v if pd.isna(v) else str(v)).astype("str")
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


class OwnMeanFill(BaseEstimator, TransformerMixin):
    """Cells 2 and 3: every table is filled with its own column means."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "OwnMeanFill":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        for col in X.select_dtypes(include=[np.number]).columns.values:
            if X[col].isnull().sum() > 0:
                X[col] = X[col].fillna(X[col].mean())
        return X


class CorrelatedFloatColumns(BaseEstimator, TransformerMixin):
    """Cells 5 and 7: drop the later of numeric pairs correlated above 0.95, keep float64."""

    def __init__(self, threshold: float = 0.95) -> None:
        self.threshold = threshold

    def fit(self, X: pd.DataFrame, y: Any = None) -> "CorrelatedFloatColumns":
        correl_matrix = X.corr(numeric_only=True).abs()
        upper = correl_matrix.where(np.triu(np.ones(correl_matrix.shape), k=1).astype(bool))
        drop = [column for column in upper.columns if any(upper[column] > self.threshold)]
        self.columns_ = list(X.drop(columns=drop).select_dtypes(include=[np.float64]).columns)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return X[self.columns_]


class AuthorTree(ClassifierMixin, BaseEstimator):
    """Cells 6 and 11–13: default yes/no, the tree fitted on the author's 85 %."""

    def __init__(self, random_state: int = 0, min_samples_split: int = 2,
                 min_samples_leaf: int = 1) -> None:
        self.random_state = random_state
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf

    def fit(self, X: pd.DataFrame, y: Any) -> "AuthorTree":
        loss = pd.Series(np.asarray(y), index=X.index)
        loss_factor = (loss != 0).astype(loss.dtype)
        x_train, _, y_train, _ = train_test_split(X, loss_factor, test_size=0.15,
                                                  random_state=AUTHOR_SPLIT_SEED)
        self.model_ = DecisionTreeClassifier(random_state=self.random_state,
                                             min_samples_split=self.min_samples_split,
                                             min_samples_leaf=self.min_samples_leaf)
        self.model_.fit(x_train, y_train)
        self.classes_ = self.model_.classes_
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.model_.predict(X)


def build_pipeline() -> Pipeline:
    return Pipeline([
        ("impute", OwnMeanFill()),
        ("select", CorrelatedFloatColumns()),
        ("model", AuthorTree()),
    ])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    train, held = frame.loc[~test], frame.loc[test]
    pipeline.fit(train.drop(columns=[TARGET]), train[TARGET])
    predicted = pipeline.predict(held.drop(columns=[TARGET]))
    metric = mean_absolute_error(held[TARGET], predicted)
    return RunResult(float(metric), held.index.to_numpy(), np.asarray(predicted))
