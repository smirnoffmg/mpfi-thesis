"""CES adapter: Kaggle kernel elnazalikarami/loan-default-prediction (E70, 01.11.2026).

loan-default-prediction: the loss on a loan, 0–100, scored by MAE. The author fits a
random forest classifier on the loss as a class (one class per loss value) and submits
the predicted class as the loss (cell 30). The notebook's model re-expressed as a
scikit-learn Pipeline; the notebook is not executed. Cell numbers are those of
loan-default-prediction.ipynb (0-based; every cell of this notebook is a code cell).

  clean    — in `run`, on the training part only (cells 9, 11): the gaps of every numeric
             column are filled with that column's mean over the whole training part, then
             every row with a gap left is dropped. Only the text columns still have gaps
             (the integers too large for int64 of f137, f138, … that pandas reads as
             object), so the rows dropped are those with a gap there: 1656 of the 80000 of
             the shared training part. A Pipeline step cannot drop rows, and the fill must
             see the rows dropped after it, so both stay outside the pipeline.
  columns  — the numeric columns of the table without id and loss (cells 13–15); the text
             columns are left out. loss is the target (cell 15).
  select   — the author's feature selection (cells 15–23), fitted on the rows the pipeline
             is given: train_test_split(test_size=0.2, random_state=42) of them (cell 15);
             mean imputation and StandardScaler fitted on the 80 % (cells 16–17);
             LogisticRegression() with its defaults on the loss classes (cell 21); eli5
             PermutationImportance(random_state=1) of that model on the first 1000 rows of
             the 20 % (cell 22); SelectFromModel(threshold=0.001, prefit=True) keeps the
             columns whose mean importance reaches 0.001 (cell 23). It hands on the kept
             columns as they came: the author applies the mask after a second imputation and
             scaling fitted on all rows (cell 28), and both work column by column.
  impute   — SimpleImputer(strategy='mean') refitted on all rows given (cells 16, 28). On
             the holdout it fills gaps with the means of the cleaned training part, which is
             what cell 13 fills the author's test table with.
  scale    — StandardScaler refitted on all rows given (cells 16, 28).
  model    — RandomForestClassifier(n_estimators=10, criterion='entropy') (cell 27),
             refitted on all rows given (cell 30); the prediction is its class, as
             submitted. The author leaves it unseeded; here it takes the model seed
             (user decision 01.11 (a)).

Not carried over: the plotting imports and the looks at the tables and their gaps
(cells 2, 4–8, 10, 12, 18, 24, 25, 31), the 5-fold cross-validation score of the forest
on the 80 % (cells 26–27: a report; the forest is refitted in cell 30), the eli5 weight
table (the display of cell 22), the sample submission and the submission file (cells 29,
32). Cell 13's second fill of the training part finds no gap left and changes nothing;
cell 15's drop of rows without loss finds none.

The notebook is the notebook of ma12492002/ml-loan-default-prediction (also in the frame)
with the gap handling of cells 7–13 added and id read as a column instead of the index;
the selection and the model are the same.

On today's libraries (20.10/7): LogisticRegression's lbfgs stops at max_iter=100 on the
loss classes without converging, as it does in the original run here; eli5 0.16 is the
release for today's scikit-learn. The E71 check runs the original in this same
environment.

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`, regression,
not stratified), metric MAE of the submitted class against the loss, as the competition
scores it; predictions are those classes.

Data: the competition's training frame as check-data built it (E65), cached as
<data_dir>/frame.parquet on first load; its columns of integers too large for int64 are
kept as text, which is also why the author's selection of numeric columns drops them.
"""

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from eli5.sklearn import PermutationImportance
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectFromModel
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "elnazalikarami/loan-default-prediction"
COMPETITION = "loan-default-prediction"
TASK = "regression"
TARGET = "loss"
METRIC = "mae"
MSS_COLUMNS = ("f465", "f530", "f658")  # 20.10/4
SPLIT_SEED = kaggle.SPLIT_SEED
AUTHOR_SPLIT_SEED = 42
AUTHOR_PERM_SEED = 1


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    # Integers past 2**64 (f137, f138, …) are read as Python ints, which parquet cannot
    # hold; they are kept as their text.
    for column in frame.columns[frame.dtypes == object]:
        frame[column] = frame[column].map(lambda v: v if pd.isna(v) else str(v)).astype("str")
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def clean_training_part(train: pd.DataFrame) -> pd.DataFrame:
    numeric = train.select_dtypes(include="number").columns
    train = train.copy()
    train[numeric] = train[numeric].fillna(train[numeric].mean())
    return train.dropna()


def _features(frame: pd.DataFrame) -> pd.DataFrame:
    numeric = frame.select_dtypes(include="number")
    return numeric.drop(columns=["id", TARGET], errors="ignore")


def _scaling() -> Pipeline:
    return Pipeline(steps=[("imputer", SimpleImputer(strategy="mean")), ("scaler", StandardScaler())])


class PermutationSelection(BaseEstimator, TransformerMixin):
    """Cells 15–23: columns a logistic model loses accuracy without, on the author's split."""

    def __init__(self, split_seed: int = AUTHOR_SPLIT_SEED, perm_seed: int = AUTHOR_PERM_SEED,
                 threshold: float = 0.001, perm_rows: int = 1000) -> None:
        self.split_seed = split_seed
        self.perm_seed = perm_seed
        self.threshold = threshold
        self.perm_rows = perm_rows

    def fit(self, X: pd.DataFrame, y: Any) -> "PermutationSelection":
        X_train, X_valid, y_train, y_valid = train_test_split(
            X, y, test_size=0.2, random_state=self.split_seed
        )
        scaling = _scaling()
        X_train_trans = pd.DataFrame(scaling.fit_transform(X_train), columns=X_train.columns)
        X_valid_trans = pd.DataFrame(scaling.transform(X_valid), columns=X_train.columns)
        model = LogisticRegression().fit(X_train_trans, y_train)
        perm = PermutationImportance(model, random_state=self.perm_seed).fit(
            X_valid_trans.head(self.perm_rows), y_valid.head(self.perm_rows)
        )
        self.support_ = SelectFromModel(perm, threshold=self.threshold, prefit=True).get_support()
        self.columns_ = list(X.columns[self.support_])
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return X[self.columns_]


def build_pipeline() -> Pipeline:
    return Pipeline([
        ("select", PermutationSelection()),
        ("impute", SimpleImputer(strategy="mean")),
        ("scale", StandardScaler()),
        ("model", RandomForestClassifier(n_estimators=10, criterion="entropy")),
    ])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    train, held = clean_training_part(frame.loc[~test]), frame.loc[test]
    pipeline.fit(_features(train), train[TARGET])
    predicted = pipeline.predict(_features(held))
    metric = mean_absolute_error(held[TARGET], predicted)
    return RunResult(float(metric), held.index.to_numpy(), np.asarray(predicted))
