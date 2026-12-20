"""CES adapter: Kaggle kernel niraligala/loan-default-prediction-n (E70, 01.11.2026).

loan-default-prediction: the loss on a loan, 0–100, scored by MAE. The author turns the
loss into default yes/no (cell 19) and submits the predicted class as the loss (cells
47–50). The notebook's model re-expressed as a scikit-learn Pipeline; the notebook is not
executed. Cell numbers are those of loan-default-prediction-n.ipynb.

  columns  — the float64 and int64 columns of the table (cell 6); the text columns go
             (the author's pandas read the integers of f137, f138, … past int64 as
             object). id stays a feature: cell 10 drops it without inplace, so the drop
             is lost; loss is taken off as the target (cell 11).
  impute   — column means (cells 8 and 44). The author fits the imputer on the rows he
             trains on and again, apart, on the test table: the means are always those of
             the rows being transformed, which is what this step does in fit and predict.
  select   — on the rows given to fit (cells 12–17): of every pair of columns with
             absolute Pearson correlation above 0.8 the later one is dropped (upper
             triangle of DataFrame.corr), then the columns with a single value.
  model    — the rows given to fit split 75/25 with random_state 42 (cell 21); on the
             three quarters, StandardScaler (cell 22) and LogisticRegressionCV(random_state=0)
             with its defaults: ten C, five stratified folds, lbfgs, 100 iterations (cell 24).
             For prediction the test rows are standardized by a scaler fitted on them
             (cell 45), as the author does, and the class is the prediction (cell 47).

The split is the author's: its seed 42 is not a model seed and stays fixed, as the
author's split seeds do in the other adapters; the model seed reaches only
LogisticRegressionCV's random_state, which lbfgs does not use, so the model is
deterministic and seeds give the same predictions.

Not transferred: EDA and printouts (cells 0, 2–5, 7, 16 first half, 18, 37–41, 43), the
duplicate-row drop of cell 9 (every row has its own id, so it drops nothing), the
validation report of the logistic model (cells 25–27), the random forest (cells 28–35:
cell 46 names the logistic model the submitted one), the submission file (cells 48–55;
cell 52 turns the frame into a CSV string and cell 54 calls to_csv on it, so the
author's last cell fails after the prediction is made).

On today's libraries (20.10/7): `np.astype(np.bool)` of cell 13 is `bool` (np.bool was
removed in numpy 1.24); lbfgs stops at 100 iterations, as for the author.

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`, regression,
not stratified), metric MAE of the submitted 0/1 against the loss, as the competition
scores it; predictions are those 0/1 classes, not labels at the class share (20.10/5):
the author's class is the submitted loss.

Data: the competition's training frame as check-data built it (E65), cached as
<data_dir>/frame.parquet on first load; its 19 columns of integers too large for int64
are kept as text.
"""

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegressionCV
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "niraligala/loan-default-prediction-n"
COMPETITION = "loan-default-prediction"
TASK = "regression"
TARGET = "loss"
METRIC = "mae"
MSS_COLUMNS = ("f465", "f530", "f658")  # 20.10/4
# LogisticRegressionCV lives inside the wrapper; mpfi moves its settings by name (PPS).
MODEL_PARAMS = ("Cs", "max_iter")
SPLIT_SEED = kaggle.SPLIT_SEED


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
        return X.select_dtypes(include=["float64", "int64"]).drop(columns=[TARGET], errors="ignore")


class BatchMeanImputer(BaseEstimator, TransformerMixin):
    """Cells 8 and 44: the imputer is fitted on whatever table it fills."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "BatchMeanImputer":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        imputer = SimpleImputer(missing_values=np.nan, strategy="mean").fit(X)
        filled = pd.DataFrame(imputer.transform(X))
        filled.columns = X.columns
        return filled


class AuthorSelection(BaseEstimator, TransformerMixin):
    """Cells 12–17: correlated columns (> 0.8), then single-valued ones."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorSelection":
        corr_matrix = X.corr().abs()
        upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
        correlated = [column for column in upper.columns if any(upper[column] > 0.8)]
        kept = X.drop(columns=correlated)
        constant = [column for column in kept.columns if len(kept[column].unique()) == 1]
        self.columns_ = [column for column in kept.columns if column not in constant]
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return X[self.columns_]


class AuthorLogit(ClassifierMixin, BaseEstimator):
    """Cells 21–24 and 45–47: a fit on 75 % of the rows, test rows scaled on themselves."""

    def __init__(self, valid_seed: int = 42, random_state: int = 0, Cs: int = 10,
                 max_iter: int = 100) -> None:
        self.valid_seed = valid_seed
        self.random_state = random_state
        self.Cs = Cs
        self.max_iter = max_iter

    def fit(self, X: pd.DataFrame, y: Any) -> "AuthorLogit":
        X_fit, _, y_fit, _ = train_test_split(X, y, test_size=0.25, random_state=self.valid_seed)
        X_fit = StandardScaler().fit_transform(X_fit)
        y_fit = np.array(y_fit).reshape((-1, ))
        self.model_ = LogisticRegressionCV(random_state=self.random_state, Cs=self.Cs,
                                           max_iter=self.max_iter).fit(X_fit, y_fit)
        self.classes_ = self.model_.classes_
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.model_.predict(StandardScaler().fit_transform(X))


def build_pipeline() -> Pipeline:
    return Pipeline([
        ("columns", NumericColumns()),
        ("impute", BatchMeanImputer()),
        ("select", AuthorSelection()),
        ("model", AuthorLogit()),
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
