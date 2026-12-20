"""CES adapter: Kaggle kernel luzlilianach/trabencargado1 (E70, 03.11.2026).

shelter-animal-outcomes: what became of an animal leaving the Austin shelter (adoption,
death, euthanasia, return to owner, transfer). The notebook's model re-expressed as a
scikit-learn Pipeline; the notebook is not executed. The notebook is a single code cell
(cell 0 of trabencargado1.ipynb); line numbers are those of that cell's source.

  features — the author's code for the training table and for the test table, kept as
             written, so the parts are processed apart (lines 16–34); it is given every
             row at once, the training part first, the holdout after (`first_part` rows).
             Of each table only AnimalType, SexuponOutcome and AgeuponOutcome are kept
             (lines 16 and 27 drop the other columns by position); a gap in
             AgeuponOutcome becomes '1 month' (lines 17–18, 29–30); the three columns are
             label encoded by one LabelEncoder refitted on each column of each part
             (lines 20–24, 32–34): the holdout's codes come from the holdout itself and
             need not match the training codes, AgeuponOutcome is coded by the
             alphabetical order of its strings, and a gap in SexuponOutcome is a category
             of its own — kept as written (02.11 (e): nothing breaks on our holdout).
  rows     — the forest is fitted on 75 % of the training part only: the author's
             train_test_split(test_size=0.25, random_state=42) of lines 36–41, kept with
             its fixed seed and the order of rows it returns (the forest's bootstrap
             depends on it); done in `run`, since a Pipeline step cannot drop rows.
  model    — RandomForestClassifier(n_estimators=300, max_depth=7, random_state=0), the
             library's other defaults (lines 63–64); the run's model seed is set as its
             random_state. Its predict_proba on the test table is the submission
             (lines 71–81). The author fits it on label-encoded OutcomeType (lines 25, 36–39);
             the forest orders string classes the same alphabetical way, so it is fitted
             on the strings.

Not carried over: KMeans, AgglomerativeClustering and UMAP fitted on the validation
quarter and their scatter plots (lines 43–61) — only drawn, nothing reaches the model;
the validation accuracy (lines 66–69), which E71 replaces (20.10/6); reading
sample_submission (line 12, unused); the submission file.

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
multiclass log loss (the competition's), predictions are the classes of highest
probability. Data: the competition's training frame as check-data built it (E65),
cached as <data_dir>/frame.parquet on first load; it has no OutcomeSubtype (12.10/12).
"""

import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import log_loss
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "luzlilianach/trabencargado1"
COMPETITION = "shelter-animal-outcomes"
TASK = "multiclass"
TARGET = "OutcomeType"
METRIC = "mlogloss"
MSS_COLUMNS = ("DateTime", "Name", "SexuponOutcome")  # 20.10/4
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))

FEATURES = ["AnimalType", "SexuponOutcome", "AgeuponOutcome"]
VALID_SIZE = 0.25
VALID_SEED = 42


def part_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df[FEATURES].reset_index(drop=True).copy()
    df.loc[df["AgeuponOutcome"].isna(), "AgeuponOutcome"] = '1 month'
    lble = LabelEncoder()
    df['SexuponOutcome'] = lble.fit_transform(df['SexuponOutcome'])
    df['AnimalType'] = lble.fit_transform(df['AnimalType'])
    df['AgeuponOutcome'] = lble.fit_transform(df['AgeuponOutcome'])
    return df


class AuthorFeatures(BaseEstimator, TransformerMixin):
    """Lines 16–34: the training table and the test table, each encoded on its own."""

    def __init__(self, first_part: int = 0) -> None:
        self.first_part = first_part

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorFeatures":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        cut = self.first_part or len(X)
        train = part_features(X.iloc[:cut])
        if cut >= len(X):
            return train
        return pd.concat([train, part_features(X.iloc[cut:])], ignore_index=True)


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
        ("features", AuthorFeatures()),
        ("model", RandomForestClassifier(n_estimators=300, max_depth=7, random_state=0,
                                         n_jobs=N_JOBS)),
    ])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    train, held = frame.loc[~test], frame.loc[test]
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    if "features" in pipeline.named_steps:
        pipeline.set_params(features__first_part=len(train))
    prepare, model = pipeline[:-1], pipeline.steps[-1][1]
    features = prepare.fit_transform(pd.concat([train, held]).drop(columns=[TARGET]))
    fit_rows, held_rows = features.iloc[:len(train)], features.iloc[len(train):]
    fit_at, _ = train_test_split(np.arange(len(train)), test_size=VALID_SIZE,
                                 random_state=VALID_SEED)
    model.fit(fit_rows.iloc[fit_at], train[TARGET].to_numpy()[fit_at])
    probabilities = model.predict_proba(held_rows)
    metric = log_loss(held[TARGET], probabilities, labels=model.classes_)
    return RunResult(
        float(metric), held.index.to_numpy(), model.classes_[np.asarray(probabilities).argmax(axis=1)]
    )
