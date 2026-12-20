"""CES adapter: Kaggle kernel ahmedashrafahmed/predicting-a-biologicalresponse-using-randomforest (E70, 01.11.2026).

bioresponse: whether a molecule elicits a biological response. The notebook fits a
random forest, a 3-NN and a decision tree; its one submission (cells 60–64) comes from
the random forest, after which the kernel is named. That model is re-expressed here; the
notebook is not executed. Cell numbers are those of
predicting-a-biologicalresponse-using-randomforest.ipynb.

  data  — every descriptor as is, Activity (the first column) the target (cell 20).
  model — train_test_split of the training rows (test_size 0.25, shuffle, random_state
          33; cell 26), then RandomForestClassifier(gini, 100 trees, max_depth 20,
          random_state 33) fitted on its 75 % part (cell 28). The submission predicts
          with this model as fitted (cell 60); the quarter held out is never folded back.

The author's split keeps his seed 33; the run's model seed replaces the forest's seed 33.

Not carried over: the exploration — head, describe, info, correlations, gaps,
duplicates, the class count plot (cells 0, 6–18, 22, 24); the train/test scores and
importances (cell 30); the KNN and decision tree (cells 32–38), which the submission does
not use; the confusion matrices, heatmaps and scores on the author's quarter (cells
40–58). The submission writes max(P(0), P(1)) as PredictedProbability (cell 62), the
probability of the predicted class rather than of Activity 1; here P(Activity = 1) is
kept for the metric, the forest being the same.

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
ROC AUC, predictions are labels at the training part's class share (20.10/5).
"""

import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "ahmedashrafahmed/predicting-a-biologicalresponse-using-randomforest"
COMPETITION = "bioresponse"
TASK = "binary"
TARGET = "Activity"
METRIC = "roc_auc"
MSS_COLUMNS = ("D27", "D15", "D19")  # 20.10/4
# The forest's settings live inside the wrapper; mpfi moves them by name (PPS).
MODEL_PARAMS = ("max_depth", "min_samples_leaf")
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))
AUTHOR_SEED = 33
TEST_SIZE = 0.25


class SplitForest(ClassifierMixin, BaseEstimator):
    """Cells 26 and 28: the forest fitted on the author's 75 % part of the rows it is given."""

    # min_samples_leaf is scikit-learn's default of 1, which the author leaves unset.
    def __init__(self, valid_seed: int = AUTHOR_SEED, random_state: int = AUTHOR_SEED,
                 n_estimators: int = 100, max_depth: int = 20, min_samples_leaf: int = 1) -> None:
        self.valid_seed = valid_seed
        self.random_state = random_state
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "SplitForest":
        X_train, _, y_train, _ = train_test_split(X, y, test_size=TEST_SIZE, shuffle=True,
                                                  random_state=self.valid_seed)
        self.model_ = RandomForestClassifier(criterion='gini', n_estimators=self.n_estimators,
                                             max_depth=self.max_depth,
                                             min_samples_leaf=self.min_samples_leaf,
                                             random_state=self.random_state, n_jobs=N_JOBS)
        self.model_.fit(X_train, y_train)
        self.classes_ = self.model_.classes_
        return self

    def predict_proba(self, X: Any) -> np.ndarray:
        return self.model_.predict_proba(X)


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    return Pipeline([("model", SplitForest())])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    features = frame.drop(columns=[TARGET])
    pipeline.fit(features.loc[~test], frame.loc[~test, TARGET])
    probabilities = pipeline.predict_proba(features.loc[test])[:, 1]
    metric = roc_auc_score(frame.loc[test, TARGET], probabilities)
    labels = kaggle.labels_at_share(probabilities, float(frame.loc[~test, TARGET].mean()))
    return RunResult(float(metric), frame.index[test].to_numpy(), labels)
