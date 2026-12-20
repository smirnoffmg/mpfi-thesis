"""CES adapter: Kaggle kernel slimlearn/lwk-acada-module6 (E70, 04.11.2026).

shelter-animal-outcomes: the outcome of an animal leaving the Austin shelter (five
classes). The notebook's decision tree re-expressed as a scikit-learn Pipeline; the
notebook is not executed. Cell numbers are those of lwk-acada-module6.ipynb.

  impute   — SimpleImputer(most_frequent) on SexuponOutcome and AgeuponOutcome of the
             training rows (cell 12); the test rows get AgeuponOutcome only, filled with
             their own most frequent value (cell 60 refits the imputer on the test set).
  age      — AgeuponOutcome as years: the number over 1, 12, 52 or 365 by the unit
             (cells 17–18, 61).
  model    — on the training rows only: the 464 breeds and 89 colours with the fewest
             rows dropped (the counting loops of cells 25, 30, 32 over the training rows
             in their order, the drops of cells 33–34, breeds first, both lists taken
             before any drop); then a 70/30 train_test_split (cell 41) and a
             DecisionTreeClassifier with default settings fitted on the 70 % (cell 52,
             `dtc_train`, the model the author names in cell 53 and submits in cell 64).
             Inside it, the encoding: Breed and Color as Mix/Pure (cells 37–38, 61),
             AnimalID, Name and DateTime dropped (cells 39, 62), one-hot AnimalType,
             SexuponOutcome, Breed, Color by pd.get_dummies (cells 40, 63).

Seeds (01.11 a): the author seeds neither the split nor the tree; both take the run's
model seed. The counts 464 and 89 are typed in by the author, chosen by trial and error
so the Kaggle train keeps as many breeds and colours as the Kaggle test has
(cells 29–32, markdown 31); they are kept as written, applied to the training part.

Not transferred: EDA and plots (cells 2–11, 13–16, 19–27 except the AgeGroup column of
cell 22, which only cell 39 drops again), the random forests, logistic regression and
`dtc_test` of cells 50–52 (accuracy printouts; `dtc_test` is fitted on the author's
validation rows and never submits), the submission file (cells 64–69: the predicted
labels as one-hot columns).

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`); the author
submits hard labels as one-hot columns, so the metric is accuracy, the measure the
notebook prints (cells 50–52), and predictions are the labels.

Data: the competition's training frame as check-data built it (E65), cached as
<data_dir>/frame.parquet on first load.
"""

import re
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin, clone
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "slimlearn/lwk-acada-module6"
COMPETITION = "shelter-animal-outcomes"
TASK = "multiclass"
TARGET = "OutcomeType"
METRIC = "accuracy"
MSS_COLUMNS = ("DateTime", "Name", "SexuponOutcome")  # 20.10/4
SPLIT_SEED = kaggle.SPLIT_SEED

TRAIN_IMPUTED = ["SexuponOutcome", "AgeuponOutcome"]
TEST_IMPUTED = ["AgeuponOutcome"]
DROPPED = ["AnimalID", "Name", "DateTime"]
DUMMIES = ["AnimalType", "SexuponOutcome", "Breed", "Color"]


class OwnModeImputer(BaseEstimator, TransformerMixin):
    """Cells 12 and 60: each part is filled with its own most frequent value."""

    def __init__(self, train_columns: list[str] | None = None,
                 test_columns: list[str] | None = None) -> None:
        self.train_columns = train_columns
        self.test_columns = test_columns

    def _fill(self, X: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
        X = X.copy()
        X.loc[:, columns] = SimpleImputer(strategy="most_frequent").fit_transform(X.loc[:, columns])
        return X

    def fit(self, X: pd.DataFrame, y: Any = None) -> "OwnModeImputer":
        return self

    def fit_transform(self, X: pd.DataFrame, y: Any = None, **fit_params: Any) -> pd.DataFrame:
        return self._fill(X, list(self.train_columns or TRAIN_IMPUTED))

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return self._fill(X, list(self.test_columns or TEST_IMPUTED))


def age_to_years(text: str) -> float:
    key = text.split()
    if re.findall(r'\Ayear', key[1]):
        years = 1
    elif re.findall(r'\Amonth', key[1]):
        years = 12
    elif re.findall(r'\Aweek', key[1]):
        years = 52
    else:
        years = 365
    return int(key[0]) / years


class AgeInYears(BaseEstimator, TransformerMixin):
    def fit(self, X: pd.DataFrame, y: Any = None) -> "AgeInYears":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        X["AgeuponOutcome"] = X["AgeuponOutcome"].apply(age_to_years)
        return X


def find_mix(x: str) -> str:
    if x.find('Mix') >= 0 or x.find('/') >= 0:
        return 'Mix'
    return 'Pure'


class MixDummies(BaseEstimator, TransformerMixin):
    """Cells 37–40 and 61–63: Mix/Pure, irrelevant columns dropped, one-hot."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "MixDummies":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        X["Breed"] = X.Breed.apply(find_mix)
        X["Color"] = X.Color.apply(find_mix)
        X = X.drop(DROPPED, axis=1)
        return pd.get_dummies(X, columns=DUMMIES)


def least_frequent(values: pd.Series, n: int) -> list[Any]:
    """Cells 30 and 32: values with 1, 2, ... rows, in order of first appearance, until n."""
    counts = Counter(values)
    if n > len(counts):
        # the author's loop never ends here; a CES worker must fail, not hang
        raise ValueError(f"{n} values requested, {len(counts)} distinct")
    picked: list[Any] = []
    number = 0
    while len(picked) < n:
        number += 1
        for x in counts:
            if counts[x] == number and len(picked) < n:
                picked.append(x)
    return picked


class RareDropSplitFit(ClassifierMixin, BaseEstimator):
    """Cells 30–34 and 41: rare breeds and colours dropped, the estimator fitted on 70 %."""

    def __init__(self, estimator: Any = None, n_breeds: int = 464, n_colors: int = 89,
                 test_size: float = 0.3, random_state: int | None = None) -> None:
        self.estimator = estimator
        self.n_breeds = n_breeds
        self.n_colors = n_colors
        self.test_size = test_size
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y: Any) -> "RareDropSplitFit":
        y = pd.Series(np.asarray(y), index=X.index)
        breeds = least_frequent(X["Breed"], self.n_breeds)
        colors = least_frequent(X["Color"], self.n_colors)
        keep = ~X["Breed"].isin(breeds) & ~X["Color"].isin(colors)
        self.n_dropped_ = int((~keep).sum())
        X, y = X.loc[keep], y.loc[keep]
        X_fit, _, y_fit, _ = train_test_split(X, y, test_size=self.test_size,
                                              random_state=self.random_state)
        self.estimator_ = clone(self.estimator).fit(X_fit, y_fit)
        self.classes_ = self.estimator_.classes_
        return self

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
    tree = Pipeline([("encode", MixDummies()), ("tree", DecisionTreeClassifier())])
    return Pipeline([
        ("impute", OwnModeImputer()),
        ("age", AgeInYears()),
        ("model", RareDropSplitFit(tree)),
    ])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    features = frame.drop(columns=[TARGET])
    pipeline.fit(features.loc[~test], frame.loc[~test, TARGET])
    # Fixed-width strings: an object array of labels would need pickle to be stored.
    predicted = np.asarray(pipeline.predict(features.loc[test]), dtype=str)
    metric = accuracy_score(frame.loc[test, TARGET], predicted)
    return RunResult(float(metric), frame.index[test].to_numpy(), predicted)
