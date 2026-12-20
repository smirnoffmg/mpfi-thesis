"""CES adapter: Kaggle kernel vinaykumars/loan-default-prediction (E70, 03.11.2026).

loan-default-prediction: the loss on a loan, 0–100, scored by MAE. The author turns the
loss into default yes/no (cell 33) and submits the random forest's predicted class
(`loss_as_binary`, cells 58, 63, 67). The notebook's model re-expressed as a scikit-learn
Pipeline; the notebook is not executed. Cell numbers are those of
loan-default-prediction.ipynb (0-based, markdown and raw cells counted).

  columns  — the float64 and int64 columns of the table (cell 11): the text columns go
             (the integers of f137, f138, … past int64 are text to pandas, cell 10), f466
             (uint64 in the frame, float64 as read_csv reads it, cell 6) stays as float, id
             is dropped (cell 18), loss is the target (cell 22).
  impute   — the gaps of every column filled with that column's mean over the table being
             filled (cells 15 and 55): the training part's means in fit, the test table's
             own means in prediction, as the author fills the test table on its own.
  select   — on the rows given to fit (cells 21–43): the rows shuffled by
             DataFrame.sample(frac=1, random_state=2) (cell 21); of every pair of columns
             with absolute Pearson correlation above 0.8 the later one is dropped (upper
             triangle, cells 22–26); columns whose correlation with the loss is NaN (a
             single value) are dropped (cells 27–29); then train_test_split(test_size=0.2,
             random_state=42) of the shuffled rows (cell 34), StandardScaler on the 80 %,
             RandomForestClassifier(n_estimators=15) on default yes/no (cells 33, 39), and
             the columns whose importance is below 0.0025 are dropped (cells 41–43).
  model    — the same shuffle and split of the rows given (cells 21, 44), StandardScaler
             fitted on the 80 % and RandomForestClassifier(n_estimators=15) fitted on them
             (cells 44–47, RFC_imp). For prediction the test rows are standardized by a
             scaler fitted on them (cell 57), as the author does, and the class is the
             prediction (cell 58).

The submitted model is RFC_imp, the forest on the reduced columns: the author writes both
forests' submissions (cell 67), says the reduced one improved the F score (cell 48) and
writes its file last; the first forest serves here, as for the author, only to rank the
columns. Both forests carry the author's random_state=42; here both take the model seed
(42 is the author's run). The shuffle seed 2 and split seed 42 are the author's split
seeds and stay fixed, as split seeds do in the other adapters.

Not transferred: the walk through the input folder and the looks at the tables (cells 0,
3–5, 8–9, 12–14, 16, 19, 30, 50–52, 54, 56, 61, 64), the text columns kept aside in cell 7
(never used), the logistic regression and XGBoost of cell 39 and the cross-validation
scores, accuracy and F1 of every model (cells 36–39, 46–47: reports; the forests are
fitted before them and kept), the first forest's submission (cells 58–62: RFC on all
selected columns), the class probabilities (cell 59, rounded `default_prob` column), the
submission files and links (cells 60–69).

On today's libraries (20.10/7): `.astype(np.bool)` of cell 23 is `bool` (np.bool was
removed in numpy 1.24).

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`, regression,
not stratified), metric MAE of the submitted 0/1 class against the loss; predictions are
those 0/1 classes, not labels at the class share (20.10/5): the author's class is what he
submits.

Data: the competition's training frame as check-data built it (E65), cached as
<data_dir>/frame.parquet on first load; its columns of integers too large for int64 are
kept as text.
"""

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "vinaykumars/loan-default-prediction"
COMPETITION = "loan-default-prediction"
TASK = "regression"
TARGET = "loss"
METRIC = "mae"
MSS_COLUMNS = ("f465", "f530", "f658")  # 20.10/4
# The forests live inside the wrappers; mpfi moves their settings by name (PPS).
MODEL_PARAMS = ("model__n_estimators",)
SPLIT_SEED = kaggle.SPLIT_SEED
AUTHOR_SEED = 42
SHUFFLE_SEED = 2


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
    """Cells 11 and 18."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "NumericColumns":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        # f466 holds integers past int64: uint64 in the frame, float64 to the author's
        # read_csv (cell 6 counts 653 float columns), so it is a float feature here too.
        X = X.astype({c: "float64" for c in X.columns if X[c].dtype == "uint64"})
        numeric = X.select_dtypes(include=["float64", "int64"])
        return numeric.drop(columns=["id", TARGET], errors="ignore")


class BatchMeanFill(BaseEstimator, TransformerMixin):
    """Cells 15 and 55: every table is filled with its own column means."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "BatchMeanFill":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return X.fillna(X.mean(), inplace=False)


def _default(y: Any) -> np.ndarray:
    return (np.asarray(y) > 0).astype(np.asarray(y).dtype)


def _author_split(X: pd.DataFrame, y: Any) -> tuple[pd.DataFrame, np.ndarray]:
    """Cells 21, 33–35 and 44–45: shuffle with seed 2, keep the 80 % of split seed 42."""
    shuffled = X.sample(frac=1, random_state=SHUFFLE_SEED)
    target = pd.Series(_default(y), index=X.index).loc[shuffled.index]
    x_train, _, y_train, _ = train_test_split(shuffled, target, test_size=0.2, random_state=AUTHOR_SEED)
    return x_train, np.array(y_train).reshape((-1, ))


class AuthorSelection(BaseEstimator, TransformerMixin):
    """Cells 21–43: correlated (> 0.8) and single-valued columns, then low forest importance."""

    def __init__(self, random_state: int = AUTHOR_SEED, n_estimators: int = 15,
                 threshold: float = 0.0025) -> None:
        self.random_state = random_state
        self.n_estimators = n_estimators
        self.threshold = threshold

    def fit(self, X: pd.DataFrame, y: Any) -> "AuthorSelection":
        shuffled = X.sample(frac=1, random_state=SHUFFLE_SEED)
        loss = pd.Series(np.asarray(y), index=X.index).loc[shuffled.index]
        corr_matrix = shuffled.corr().abs()
        upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
        correlated = [column for column in upper.columns if any(upper[column] > 0.8)]
        kept = shuffled.drop(columns=correlated)
        corr_tar = kept.corrwith(loss).to_frame().transpose()
        kept = kept.drop(columns=corr_tar.columns[corr_tar.isna().any()].to_list())
        x_train, y_train = _author_split(X[kept.columns], y)
        forest = RandomForestClassifier(n_estimators=self.n_estimators, random_state=self.random_state)
        forest.fit(StandardScaler().fit_transform(x_train), y_train)
        importance = pd.Series(forest.feature_importances_, index=kept.columns)
        self.columns_ = [column for column in kept.columns if not importance[column] < self.threshold]
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return X[self.columns_]


class AuthorForest(ClassifierMixin, BaseEstimator):
    """Cells 44–47 and 57–58: a fit on the author's 80 %, test rows scaled on themselves."""

    def __init__(self, random_state: int = AUTHOR_SEED, n_estimators: int = 15) -> None:
        self.random_state = random_state
        self.n_estimators = n_estimators

    def fit(self, X: pd.DataFrame, y: Any) -> "AuthorForest":
        x_train, y_train = _author_split(X, y)
        self.model_ = RandomForestClassifier(n_estimators=self.n_estimators,
                                             random_state=self.random_state)
        self.model_.fit(StandardScaler().fit_transform(x_train), y_train)
        self.classes_ = self.model_.classes_
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.model_.predict(StandardScaler().fit_transform(X))


def build_pipeline() -> Pipeline:
    return Pipeline([
        ("columns", NumericColumns()),
        ("impute", BatchMeanFill()),
        ("select", AuthorSelection()),
        ("model", AuthorForest()),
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
