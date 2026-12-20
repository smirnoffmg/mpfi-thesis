"""CES adapter: Kaggle kernel xiziling/deal-with (E70, 02.11.2026).

shelter-animal-outcomes: what became of an animal leaving the Austin shelter (adoption,
death, euthanasia, return to owner, transfer). The script's decision tree re-expressed as
a scikit-learn Pipeline; the script is not executed. Line numbers are those of
deal-with.py.

  rows     — the first 10000 rows of the training table only (line 14, "in order to save
             time"): here the first 10000 rows of the training part, taken in `run`.
  encode   — positional columns of train.values (lines 16–25): one 0/1 column per value of
             AnimalType, SexuponOutcome, Breed and Color, in that order, a gap matching no
             value (lines 29–38); age in days, the number times 365/30/7/1 for
             years/months/weeks/days, a gap 0 (lines 39–57); year, month, day, hour and
             minute of DateTime (lines 58–76); TF-IDF of Name with a gap as "0", dense
             (lines 78–85). Fitted on the training rows: the values and the vocabulary
             are those of the training part.
  target   — OutcomeType one-hot in the same loop (line 29), five 0/1 columns the tree
             learns together (line 88).
  model    — DecisionTreeClassifier(max_depth=40), multi-output over the five columns
             (lines 104–105).
  decode   — the author's rule (lines 110–151): a prediction equal to the first, second,
             third or fourth unit vector is Transfer, Adoption, Return_to_owner or Died;
             anything else (no 1, or several) is Euthanasia.

Two behaviours of the script that would not run as written on any data, patched the same
way here and in the original (decision 02.11 (e), original-env/patches.md):
  - the categories come from set(L), whose order of strings changes with every Python
    process (hash randomisation), so the feature columns and the meaning of each target
    column would be redrawn at every run. Feature values are taken in sorted order; the
    target columns in the order the author's decoding names (Transfer, Adoption,
    Return_to_owner, Died, Euthanasia), so the decode of lines 110–151 holds.
  - the script never encodes test.csv: its submission predicts the first 100 training
    rows (line 107, "use training data") under ids 1–100. The holdout is encoded by the
    same code with the training part's values and vocabulary and predicted by the tree.

The author leaves the tree unseeded; it takes the model seed (decision 01.11 (a)).

Not carried over: the 10-fold cross-validation over eleven depths and its plot
(lines 90–102), which the submission does not use; the submission file (lines 153–155);
the unused OutcomeSubtype column (line 20; not in the competition frame, 12.10/12).

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
multiclass log loss (the competition's) on the decoded one-hot submission, predictions are
the decoded classes.
"""

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import log_loss
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "xiziling/deal-with"
COMPETITION = "shelter-animal-outcomes"
TASK = "multiclass"
TARGET = "OutcomeType"
METRIC = "mlogloss"
MSS_COLUMNS = ("DateTime", "Name", "SexuponOutcome")  # 20.10/4
SPLIT_SEED = kaggle.SPLIT_SEED

TRAIN_ROWS = 10000
ONE_HOT = ("AnimalType", "SexuponOutcome", "Breed", "Color")
AUTHOR_CLASSES = ("Transfer", "Adoption", "Return_to_owner", "Died", "Euthanasia")
UNITS = (("years", "365"), ("year", "365"), ("months", "30"), ("month", "30"),
         ("weeks", "7"), ("week", "7"), ("days", "1"), ("day", "1"))


def _values(column: pd.Series) -> np.ndarray:
    return np.array([np.nan if pd.isna(x) else x for x in column], dtype=object)


def _age_days(a: Any) -> int:
    if type(a) == float:  # noqa: E721 — the author's gap test
        parts = ["0", "0"]
    else:
        parts = a.split(" ")
        for unit, days in UNITS:
            parts = [parts[0], parts[1].replace(unit, days)]
    return int(parts[0]) * int(parts[1])


def _date_parts(dt: str) -> list[int]:
    a = dt.split("-")
    b = a[2].split(" ")
    c = b[1].split(":")
    return [int(a[0]), int(a[1]), int(b[0]), int(c[0]), int(c[1])]


class AuthorEncoding(BaseEstimator, TransformerMixin):
    """Lines 16–85: value indicators, age in days, date parts and TF-IDF of the name."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorEncoding":
        self.categories_ = {
            c: np.array(sorted(set(_values(X[c])), key=str)) for c in ONE_HOT
        }
        self.vectorizer_ = TfidfVectorizer().fit(self._names(X))
        return self

    @staticmethod
    def _names(X: pd.DataFrame) -> list[str]:
        return ["0" if type(x) == float else x for x in _values(X["Name"])]  # noqa: E721

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        columns: list[Any] = []
        for c in ONE_HOT:
            values = _values(X[c])
            columns += [np.array([1 if x == s else 0 for x in values]) for s in self.categories_[c]]
        columns.append([_age_days(a) for a in _values(X["AgeuponOutcome"])])
        columns += list(zip(*[_date_parts(d) for d in X["DateTime"]]))
        coded = np.array(columns).transpose()
        names = self.vectorizer_.transform(self._names(X)).toarray()
        return np.hstack((coded, names))


def author_targets(y: pd.Series) -> np.ndarray:
    """Line 29 on OutcomeType, columns in the order the decoding of lines 110–151 names."""
    values = _values(y)
    return np.array([[1 if x == s else 0 for s in AUTHOR_CLASSES] for x in values])


def author_decode(predicted: np.ndarray) -> np.ndarray:
    labels = []
    for pred in predicted:
        unit = [i for i in range(4) if list(pred) == [int(j == i) for j in range(5)]]
        labels.append(AUTHOR_CLASSES[unit[0]] if unit else AUTHOR_CLASSES[4])
    return np.array(labels, dtype=object)


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    return Pipeline([
        ("encode", AuthorEncoding()),
        ("model", DecisionTreeClassifier(max_depth=40)),
    ])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    train, held = frame.loc[~test].iloc[:TRAIN_ROWS], frame.loc[test]
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    pipeline.fit(train.drop(columns=[TARGET]), author_targets(train[TARGET]))
    predicted = author_decode(pipeline.predict(held.drop(columns=[TARGET])))
    classes = np.array(sorted(AUTHOR_CLASSES))
    probabilities = (predicted[:, None] == classes[None, :]).astype(float)
    metric = log_loss(held[TARGET], probabilities, labels=classes)
    return RunResult(float(metric), held.index.to_numpy(), predicted)
