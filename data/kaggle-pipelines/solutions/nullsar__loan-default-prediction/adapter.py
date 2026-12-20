"""CES adapter: Kaggle kernel nullsar/loan-default-prediction (E70, transfer of 03.11.2026).

loan-default-prediction: the loss on a loan in percent (0 for most loans), scored by mean
absolute error. The notebook's submitted model re-expressed as a scikit-learn Pipeline;
the notebook is not executed. Cell numbers are those of loan-default-prediction.ipynb.

  fill     — every numeric column with gaps filled with its median (cells 7–8); the
             missing-value flags the cells add are dropped again by position (cells 11–12),
             so they never reach the model. The author fills train and test each with its
             own medians; here every part is filled with the medians of the rows being
             transformed, the holdout with its own (kept as written).
  corr     — of every pair of numeric columns with |Pearson r| > 0.95 on the filled
             training rows, the later one is dropped (cells 13–14), in train and test.
             The author's matrix also holds `id` and the target `loss`; `loss` is the last
             column, so it can only drop itself (it does not on our training part) and is
             left out here; `id` stays in, as for the author.
  floats   — the float64 columns of each part (cells 22–23). Cell 26 drops f5 and f531
             from the test floats only (in the Kaggle test they are float, in the train
             int); on our parts they are int64 in both, so there is nothing to drop. Both
             parts come from one frame here, one dtype per column (f419 stays text in the
             holdout too; read from its own csv it turns float, see original-env/patches.md).
             The model gets the columns by position, as the author's scikit-learn did when
             the train names carry "_no_out" and the test names do not.
  model    — loss_fact = loss != 0 (cell 15); per float column and per class of loss_fact,
             values above the class mean + 2 std count as outliers (cell 28) and every
             training row with an outlier in any column is dropped (cells 32–34); a 30 %
             split of the remaining rows is set aside (cell 43, no seed: seeded with the
             model seed, decision 01.11/a) and LogisticRegression(penalty='l2',
             solver='lbfgs', max_iter=1000) is fitted on the rest (cell 43). Its 0/1
             labels are the submitted `loss` (cells 44–46). Outliers are found with the
             training target only (decision 02.11/c).

Not carried over: data views, gap reports and plots (cells 2–6, 9–10, 13 heatmap, 16–19,
29–31), cross-validation of a tree and kNN and the twenty-split accuracy loops (cells 35–42),
the repeated test prediction (cell 45) and the second part of the notebook on int64 columns
(cells 47–73: a tree grid and a kNN grid validated on a split, never submitted).

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`, regression, not
stratified), metric MAE of the 0/1 labels against `loss`, as Kaggle scored the submission.

Data: the competition's training frame as check-data built it (E65), cached as
<data_dir>/frame.pkl on first load (parquet cannot hold the 20-digit integers of the text
columns).
"""

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "nullsar/loan-default-prediction"
COMPETITION = "loan-default-prediction"
TASK = "regression"
TARGET = "loss"
METRIC = "mae"
MSS_COLUMNS = ("f465", "f530", "f658")  # 20.10/4
# The logistic regression is built inside the wrapper's fit; mpfi moves these by name (PPS).
MODEL_PARAMS = ("C", "max_iter")
SPLIT_SEED = kaggle.SPLIT_SEED


class OwnMedianFill(BaseEstimator, TransformerMixin):
    """Cells 7–8: gaps of numeric columns filled with the medians of the same rows."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "OwnMedianFill":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        for column in X.select_dtypes(include=[np.number]).columns:
            if X[column].isnull().any():
                X[column] = X[column].fillna(X[column].median())
        return X


class CorrelationDrop(BaseEstimator, TransformerMixin):
    """Cells 13–14: the later column of every pair with |r| > threshold is dropped."""

    def __init__(self, threshold: float = 0.95) -> None:
        self.threshold = threshold

    def fit(self, X: pd.DataFrame, y: Any = None) -> "CorrelationDrop":
        corr_matrix = X.corr(numeric_only=True).abs()
        upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
        self.to_drop_ = [column for column in upper.columns if any(upper[column] > self.threshold)]
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return X.drop(self.to_drop_, axis=1)


class FloatColumns(BaseEstimator, TransformerMixin):
    """Cells 22–23: the float64 columns of each part, passed on by position."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "FloatColumns":
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        return X.select_dtypes(include=[np.float64]).to_numpy()


class OutlierFilteredLogit(ClassifierMixin, BaseEstimator):
    """Cells 15, 28, 32–34, 43: per-class outlier rows dropped, 70 % split, logistic regression."""

    def __init__(self, C: float = 1.0, max_iter: int = 1000, test_size: float = 0.3,
                 random_state: int = 0) -> None:
        self.C = C
        self.max_iter = max_iter
        self.test_size = test_size
        self.random_state = random_state

    def fit(self, X: np.ndarray, y: Any) -> "OutlierFilteredLogit":
        frame = pd.DataFrame(X)
        loss_fact = pd.Series((np.asarray(y) != 0).astype(np.int64), index=frame.index)
        keep = pd.Series(True, index=frame.index)
        for column in frame.columns:
            for label in (0, 1):
                values = frame.loc[loss_fact == label, column]
                outliers = values > values.mean() + 2 * values.std()
                keep[values.index[outliers.to_numpy()]] = False
        X_kept, y_kept = frame.loc[keep], loss_fact.loc[keep]
        X_train, _, y_train, _ = train_test_split(
            X_kept, y_kept, test_size=self.test_size, random_state=self.random_state
        )
        self.model_ = LogisticRegression(penalty='l2', C=self.C, solver='lbfgs',
                                         max_iter=self.max_iter)
        self.model_.fit(X_train.to_numpy(), y_train.to_numpy())
        self.classes_ = self.model_.classes_
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.model_.predict_proba(X)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.model_.predict(X)


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.pkl"
    if cache.exists():
        return pd.read_pickle(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_pickle(cache)
    return frame


def build_pipeline() -> Pipeline:
    return Pipeline([
        ("fill", OwnMedianFill()),
        ("corr", CorrelationDrop()),
        ("floats", FloatColumns()),
        ("model", OutlierFilteredLogit()),
    ])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    features = frame.drop(columns=[TARGET])
    pipeline.fit(features.loc[~test], frame.loc[~test, TARGET])
    predicted = pipeline.predict(features.loc[test])
    metric = mean_absolute_error(frame.loc[test, TARGET], predicted)
    return RunResult(float(metric), frame.index[test].to_numpy(), predicted)
