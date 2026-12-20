"""CES adapter: Kaggle kernel hiro1005/shelter-animal-outcomes (E70, 05.11.2026).

shelter-animal-outcomes: the outcome of an animal leaving the Austin shelter (five
classes). The notebook's last model, a hard VotingClassifier of seven scikit-learn
classifiers, re-expressed as a scikit-learn Pipeline; the notebook is not executed.
Cell numbers are those of shelter-animal-outcomes.ipynb.

  features — one-hot columns of Breed, Color, SexuponOutcome, AnimalType and
             OutcomeSubtype, in that order, by pd.get_dummies over train and test rows
             together (cells 5, 7, 8); a missing value gets no column. Every other column
             is dropped: DateTime and AgeuponOutcome (cell 8), AnimalID, ID and Name
             (cell 9; the Name fill and regex of cell 8 feed only the dropped column).
             Like the author's concatenation it is fitted on every row at once: the
             training part first, the holdout after. OutcomeSubtype exists for training
             rows only (the Kaggle test has no such column, 12.10/12), so on the holdout
             it is missing and its dummies are zero, as for the author's test rows.
  model    — train_test_split(test_size=0.2, random_state=0) of the training rows
             (cell 9), then VotingClassifier (voting 'hard') of RandomForestClassifier(),
             SVC(random_state=0), LinearSVC(), KNeighborsClassifier(n_neighbors=3),
             DecisionTreeClassifier(max_depth=3, random_state=0), SGDClassifier() and
             GradientBoostingClassifier(random_state=0), fitted on the 80 % part
             (cell 10, vote). Labels Adoption, Died, Euthanasia, Return_to_owner,
             Transfer as 0–4 (cell 8).

Not carried over: the separate fits, scores and test predictions of the seven
classifiers and the fits of XGBClassifier, LGBMClassifier and CatBoostClassifier
(cell 10) — none of them reaches the vote's prediction (VotingClassifier refits clones);
the printed accuracies; the file listing and table displays (cells 0, 2–4, 6). The
notebook writes no submission (the one write, for the forest, is commented out); the
vote is its last test prediction and is carried over (05.11 x, 21.10/1).

Seeds: every estimator's random_state takes the model seed (the author's 0 for SVC, the
tree and the boosting; the forest, LinearSVC and SGD are unseeded in the notebook,
01.11 a); the author's split seed 0 stays fixed.

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`); the hard
vote has no probabilities, so the metric is accuracy of its labels, the score the
author prints; predictions are the class names.

Data: the competition's training frame as check-data built it (E65) with the
training-only OutcomeSubtype joined back from train.csv.gz by AnimalID, cached as
<data_dir>/frame.parquet on first load.
"""

import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin, clone
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier, VotingClassifier
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC, LinearSVC
from sklearn.tree import DecisionTreeClassifier

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "hiro1005/shelter-animal-outcomes"
COMPETITION = "shelter-animal-outcomes"
TASK = "multiclass"
TARGET = "OutcomeType"
METRIC = "accuracy"
MSS_COLUMNS = ("DateTime", "Name", "SexuponOutcome")  # 20.10/4
SPLIT_SEED = kaggle.SPLIT_SEED
TRAIN_ONLY = "OutcomeSubtype"

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))
ONE_HOT = ["Breed", "Color", "SexuponOutcome", "AnimalType", TRAIN_ONLY]
CLASSES = np.array(["Adoption", "Died", "Euthanasia", "Return_to_owner", "Transfer"])


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    raw = pd.read_csv(Path(kaggle.frame_cli.DATA_DIR) / COMPETITION / "data" / "train.csv.gz",
                      usecols=["AnimalID", TRAIN_ONLY])
    frame = frame.merge(raw, on="AnimalID", how="left", validate="one_to_one")
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


class AllDataDummies(TransformerMixin, BaseEstimator):
    """Cells 7–9: the one-hot columns of every row given, all other columns dropped."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AllDataDummies":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return pd.concat([pd.get_dummies(X[c]) for c in ONE_HOT], axis=1)


class SplitVote(ClassifierMixin, BaseEstimator):
    """Cells 9–10: the vote fitted on the author's 80 % split of the rows it is given."""

    def __init__(self, vote: Any = None, test_size: float = 0.2, split_seed: int = 0) -> None:
        self.vote = vote
        self.test_size = test_size
        self.split_seed = split_seed

    def fit(self, X: pd.DataFrame, y: Any) -> "SplitVote":
        X_fit, _, y_fit, _ = train_test_split(X, y, test_size=self.test_size,
                                              random_state=self.split_seed)
        self.vote_ = clone(self.vote).fit(X_fit, y_fit)
        self.classes_ = self.vote_.classes_
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.vote_.predict(X)


def build_pipeline() -> Pipeline:
    vote = VotingClassifier(estimators=[
        ("rf", RandomForestClassifier()),
        ("svc", SVC(random_state=0)),
        ("lsvc", LinearSVC()),
        ("knn", KNeighborsClassifier(n_neighbors=3)),
        ("decisiontree", DecisionTreeClassifier(max_depth=3, random_state=0)),
        ("sgd", SGDClassifier()),
        ("gradientboost", GradientBoostingClassifier(random_state=0)),
    ], n_jobs=N_JOBS)
    return Pipeline([("features", AllDataDummies()), ("model", SplitVote(vote))])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    train, held = frame.loc[~test], frame.loc[test]
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    rows = pd.concat([train, held.assign(**{TRAIN_ONLY: np.nan})]).drop(columns=[TARGET])
    features = pipeline[:-1].fit_transform(rows)
    model = pipeline.steps[-1][1]
    codes = pd.Series(np.arange(len(CLASSES)), index=CLASSES)
    model.fit(features.iloc[:len(train)], codes.loc[train[TARGET]].to_numpy())
    predicted = CLASSES[model.predict(features.iloc[len(train):]).astype(int)]
    metric = accuracy_score(held[TARGET].to_numpy(), predicted)
    return RunResult(float(metric), held.index.to_numpy(), predicted)
