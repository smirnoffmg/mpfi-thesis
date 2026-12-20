"""CES adapter: Kaggle kernel noewilbertipomamani/shelter-animal-outcomes-t1 (E70, 06.11.2026).

shelter-animal-outcomes: the outcome of an animal leaving the Austin shelter (adoption,
died, euthanasia, return to owner, transfer). The notebook's last submission re-expressed
as a scikit-learn Pipeline; the notebook is not executed. The notebook is one code cell
(cell 0); line numbers are those of that cell's source in original/.

  target   — OutcomeType mapped to 0–4 by the author's replace_dict (lines 34–36).
  encode   — the three columns of atrsel (line 22: AnimalType, Breed, Color), each label
             encoded by a LabelEncoder fitted on the frame it encodes (second
             transformX, lines 53–64; lines 66–67). The author encodes train and test
             each on its own, so the holdout gets its own codes, which differ from the
             training codes for the same breed or colour; kept as written (02.11 e).
  model    — GradientBoostingClassifier(n_estimators=100, random_state=42) (lines 121–122),
             fitted on the training part less a tenth held out by
             train_test_split(test_size=0.10, random_state=42) (line 71), on the three
             codes (the KMeans column is dropped before the fit, line 122).
  submit   — predict_proba of the boosting on the test frame (lines 136–139), the
             notebook's last submission (mysubmission_gbc.csv; 21.10/1).

Not transferred: the problem statement print (line 18); the NaN counts (lines 74–75);
KMeans (lines 78–79) and PCA (lines 89–90), whose outputs only feed the plot and are
dropped before every fit; the scatter plot (lines 93–103); the random forest (lines 112–116)
and its submission mysubmission.csv (lines 129–133), which the boosting's file follows
(21.10/1); the validation accuracies (lines 114–116, 123–125); the submission files.

The run's model seed goes to the boosting's random_state (the author's 42); the split of
line 71 keeps the author's fixed 42.

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
multiclass log loss on the probabilities, predictions are the argmax outcome codes.

Data: the competition's training frame as check-data built it (E65), cached as
<data_dir>/frame.parquet on first load.
"""

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin, clone
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import log_loss
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "noewilbertipomamani/shelter-animal-outcomes-t1"
COMPETITION = "shelter-animal-outcomes"
TASK = "multiclass"
TARGET = "OutcomeType"
METRIC = "mlogloss"
MSS_COLUMNS = ("DateTime", "Name", "SexuponOutcome")  # 20.10/4
MODEL_PARAMS = ("model__estimator__max_depth", "model__estimator__n_estimators")
SPLIT_SEED = kaggle.SPLIT_SEED

ATRSEL = ["AnimalType", "Breed", "Color"]
OUTCOMES = {"Adoption": 0, "Died": 1, "Euthanasia": 2, "Return_to_owner": 3, "Transfer": 4}


class OwnLabelCodes(BaseEstimator, TransformerMixin):
    """The author's transformX: each column coded by a LabelEncoder fitted on this frame."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "OwnLabelCodes":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = X[ATRSEL].copy()
        for column in ATRSEL:
            out[column] = LabelEncoder().fit_transform(X[column])
        return out


class AuthorSplitFit(ClassifierMixin, BaseEstimator):
    """Fits the estimator on the rows left after the author's 10 % validation split."""

    def __init__(self, estimator: Any = None, valid_size: float = 0.10, split_seed: int = 42) -> None:
        self.estimator = estimator
        self.valid_size = valid_size
        self.split_seed = split_seed

    def fit(self, X: pd.DataFrame, y: Any) -> "AuthorSplitFit":
        X_fit, _, y_fit, _ = train_test_split(
            X, y, test_size=self.valid_size, random_state=self.split_seed
        )
        self.estimator_ = clone(self.estimator).fit(X_fit, y_fit)
        self.classes_ = self.estimator_.classes_
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return self.estimator_.predict_proba(X)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.classes_[self.predict_proba(X).argmax(axis=1)]


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    model = AuthorSplitFit(GradientBoostingClassifier(n_estimators=100, random_state=42))
    return Pipeline([("encode", OwnLabelCodes()), ("model", model)])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    train, held = frame.loc[~test], frame.loc[test]
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    y = train[TARGET].map(OUTCOMES).to_numpy()
    pipeline.fit(train.drop(columns=[TARGET]), y)
    probabilities = pipeline.predict_proba(held.drop(columns=[TARGET]))
    truth = held[TARGET].map(OUTCOMES).to_numpy()
    metric = log_loss(truth, probabilities, labels=list(OUTCOMES.values()))
    predictions = pipeline.classes_[probabilities.argmax(axis=1)]
    return RunResult(float(metric), held.index.to_numpy(), predictions)
