"""CES adapter: Kaggle kernel shadab123456/loan-default-prediction-new (E70, 02.11.2026).

loan-default-prediction: the loss on a loan, 0–100, scored by MAE. The author turns the
loss into default yes/no (cell 38) and submits the random forest's predicted class as the
loss (cells 86–91). The notebook's model re-expressed as a scikit-learn Pipeline; the
notebook is not executed. Cell numbers are those of loan-default-prediction-new.ipynb.

  columns  — the float64 and int64 columns of the table (cell 17); the text columns go
             (cell 9: the author's pandas reads the integers of f137, f138, … past int64
             as object, and the categorical part of cells 5–16 is never used). id is
             dropped (cell 24); loss is the target (cell 36). Cell 25 keeps the first 750
             of the remaining 751 columns, which are every feature: loss is the last.
             f466 (integers up to 9.62e18) is uint64 in the frame, but the author's
             read_csv makes it float64 (cell 4 counts 653 float columns), as does the
             CSV of the E71 check; it is cast to float64 in its place.
  select   — the author's feature selection, fitted on the rows the pipeline is given:
             SimpleImputer(mean) over the numeric columns (cell 20); of every pair with
             absolute Pearson correlation above 0.9 the later column is dropped (upper
             triangle of DataFrame.corr, cells 27–30); then the columns with a single
             value (cell 35); then a RandomForestClassifier(n_estimators=250) is fitted
             twice, on train_test_split(test_size=0.25, random_state=0 and 1) of the rows,
             and the columns whose mean impurity importance is below 0.002 are dropped
             (cells 42–49). It hands on the kept columns as they came: imputation is
             column by column, so it can follow.
  impute   — SimpleImputer(mean) fitted on the rows it fills: on the training rows in fit
             (cell 20), on the test rows themselves in prediction (cell 82).
  model    — the rows given to fit split 75/25 with random_state 42 (cell 52);
             StandardScaler fitted on the three quarters (cell 53);
             RandomForestClassifier(n_estimators=15) fitted on them (cells 67–68). For
             prediction the test rows are standardized by a scaler fitted on themselves
             (cell 84), as the author does, and the class is the prediction (cell 86).

Both forests are unseeded by the author; here they take the model seed (user decision
01.11 (a)). The author's split seeds 0, 1 and 42 are not model seeds and stay fixed. The
test table imputed and scaled on its own statistics is the author's behaviour, kept
(02.11 (e)); it breaks nothing on our holdout, so it needs no patch.

Not transferred: the looks at the tables (cells 2–3, 5, 7–8, 10–11, 13, 15, 18, 22, 31,
33, 37, 39, 46, 50, 75–78, 80–81, 83, 89, 93), the categorical columns imputed with the
mode (cells 5, 14, 36: x is never used), the importance plot (cell 47), the logistic
regression (cells 57–65: cell 85 names the random forest the submitted one), the 10-fold
cross-validation score of the forest (cells 67, 70: a report; the forest is refitted in
cell 68) and its confusion matrix and F1 (cells 71–72), the submission file (cells 87–97).

On today's libraries (20.10/7): `np.bool` of cell 28 is `bool` (removed in numpy 1.24);
`sklearn.preprocessing.Imputer` of cell 0 is gone (removed in scikit-learn 0.22) and was
never used.

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`, regression,
not stratified), metric MAE of the submitted 0/1 against the loss, as the competition
scores it; predictions are those 0/1 classes, not labels at the class share (20.10/5):
the author's class is the submitted loss.

Data: the competition's training frame as check-data built it (E65), cached as
<data_dir>/frame.parquet on first load; its 19 columns of integers too large for int64
are kept as text.
"""

import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "shadab123456/loan-default-prediction-new"
COMPETITION = "loan-default-prediction"
TASK = "regression"
TARGET = "loss"
METRIC = "mae"
MSS_COLUMNS = ("f465", "f530", "f658")  # 20.10/4
# The 15-tree forest lives inside the wrapper; mpfi moves its settings by name (PPS).
MODEL_PARAMS = ("n_estimators", "max_depth")
SPLIT_SEED = kaggle.SPLIT_SEED
AUTHOR_SPLIT_SEED = 42

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))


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


class NumericColumns(BaseEstimator, TransformerMixin):
    def fit(self, X: pd.DataFrame, y: Any = None) -> "NumericColumns":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        numeric = X.select_dtypes(include=["float64", "int64", "uint64"])
        numeric = numeric.astype({c: "float64" for c in numeric.columns if numeric[c].dtype == "uint64"})
        return numeric.drop(columns=["id", TARGET], errors="ignore")


def _mean_imputed(X: pd.DataFrame) -> pd.DataFrame:
    imputer = SimpleImputer(missing_values=np.nan, strategy="mean").fit(X)
    filled = pd.DataFrame(imputer.transform(X))
    filled.columns = X.columns
    return filled


class AuthorSelection(BaseEstimator, TransformerMixin):
    """Cells 20–49: correlated (> 0.9), single-valued, then unimportant columns."""

    def __init__(self, threshold: float = 0.9, n_estimators: int = 250,
                 importance: float = 0.0020, random_state: int = 0) -> None:
        self.threshold = threshold
        self.n_estimators = n_estimators
        self.importance = importance
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y: Any) -> "AuthorSelection":
        X = _mean_imputed(X)
        corr_matrix = X.corr().abs()
        upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
        to_drop = [column for column in upper.columns if any(upper[column] > self.threshold)]
        X_1 = X.drop(columns=to_drop)
        to_drop_1 = [column for column in X_1.columns if len(X_1[column].unique()) == 1]
        X_2 = X_1.drop(columns=to_drop_1)
        y = pd.Series(np.asarray(y))
        feature_importances = np.zeros(X_2.shape[1])
        model_random = RandomForestClassifier(n_jobs=N_JOBS, n_estimators=self.n_estimators,
                                              random_state=self.random_state)
        for i in range(2):
            train_features, _, train_y, _ = train_test_split(X_2, y, test_size=0.25, random_state=i)
            model_random.fit(train_features, train_y)
            feature_importances += model_random.feature_importances_
        feature_importances = feature_importances / 2
        least = [c for c, v in zip(X_2.columns, feature_importances) if v < self.importance]
        self.columns_ = [c for c in X_2.columns if c not in set(least)]
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return X[self.columns_]


class BatchMeanImputer(BaseEstimator, TransformerMixin):
    """Cells 20 and 82: the imputer is fitted on whatever table it fills."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "BatchMeanImputer":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return _mean_imputed(X)


class AuthorForest(ClassifierMixin, BaseEstimator):
    """Cells 52–53, 67–68 and 84–86: a fit on 75 % of the rows, test rows scaled on themselves."""

    def __init__(self, valid_seed: int = AUTHOR_SPLIT_SEED, n_estimators: int = 15,
                 max_depth: int | None = None, random_state: int = 0) -> None:
        self.valid_seed = valid_seed
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y: Any) -> "AuthorForest":
        x_train, _, y_train, _ = train_test_split(X, pd.Series(np.asarray(y)), test_size=0.25,
                                                  random_state=self.valid_seed)
        X_train = StandardScaler().fit_transform(x_train)
        y_train = np.array(y_train).reshape((-1, ))
        self.model_ = RandomForestClassifier(n_estimators=self.n_estimators, max_depth=self.max_depth,
                                             random_state=self.random_state).fit(X_train, y_train)
        self.classes_ = self.model_.classes_
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.model_.predict(StandardScaler().fit_transform(X))


def build_pipeline() -> Pipeline:
    return Pipeline([
        ("columns", NumericColumns()),
        ("select", AuthorSelection()),
        ("impute", BatchMeanImputer()),
        ("model", AuthorForest()),
    ])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    train, held = frame.loc[~test], frame.loc[test]
    default = (train[TARGET] > 0).astype(float).to_numpy()
    pipeline.fit(train.drop(columns=[TARGET]), default)
    predicted = pipeline.predict(held.drop(columns=[TARGET]))
    metric = mean_absolute_error(held[TARGET], predicted)
    return RunResult(float(metric), held.index.to_numpy(), np.asarray(predicted))
