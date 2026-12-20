"""CES adapter: Kaggle kernel enotmu/simple-logistic-or-rf (E70, 31.10.2026).

shelter-animal-outcomes: what became of an animal leaving the Austin shelter (adoption,
death, euthanasia, return to owner, transfer). The notebook's submission model
re-expressed as a scikit-learn Pipeline; the notebook is not executed. Cell numbers are
those of simple-logistic-or-rf.ipynb.

  features — Name and OutcomeSubtype dropped (cell 2; OutcomeSubtype is not in the
             competition frame at all, 20.10/2 and E65), DateTime turned into Year, Month
             and ISO weekday by strptime("%Y-%m-%d %H:%M:%S") and dropped, AnimalID
             dropped (cell 2).
  encode   — pd.get_dummies over every remaining column, the numbers Year, Month and
             WeekDay included, a gap getting no dummy (cell 2). Like the author's
             train/test concatenation, it is fitted on every row at once: the training
             part first, the holdout after, so a value seen only in the holdout gets a
             column that is all zeros in training.
  model    — LogisticRegression() with the library's defaults (cell 7: the submission is
             refitted on the whole training table).

The model is deterministic: the default solver (lbfgs in today's scikit-learn; liblinear
one-vs-rest in the author's, a drift not counted as a transfer error, 20.10/7) draws no
random numbers, so the run's model seed, set as random_state, changes nothing.

Not carried over: the listing of ../input (cell 0) and head (cell 1); the 90/10
validation split, the model fitted on it and its report (cells 3–6), which the
submission does not use; the random forest (cells 4, 7), commented out by the author;
the submission file (cell 7).

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
multiclass log loss (the competition's), predictions are the classes of highest
probability.
"""

from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "enotmu/simple-logistic-or-rf"
COMPETITION = "shelter-animal-outcomes"
TASK = "multiclass"
TARGET = "OutcomeType"
METRIC = "mlogloss"
MSS_COLUMNS = ("DateTime", "Name", "SexuponOutcome")  # 20.10/4
SPLIT_SEED = kaggle.SPLIT_SEED


def _convert_date(dt: str) -> tuple[int, int, int]:
    d = datetime.strptime(dt, "%Y-%m-%d %H:%M:%S")
    return d.year, d.month, d.isoweekday()


def author_features(X: pd.DataFrame) -> pd.DataFrame:
    df = X.drop(["Name"], axis=1)
    df["Year"], df["Month"], df["WeekDay"] = zip(*df["DateTime"].map(_convert_date))
    return df.drop(["DateTime", "AnimalID"], axis=1)


class AllRowsDummies(BaseEstimator, TransformerMixin):
    """Cell 2's get_dummies over train and test together: every row it is given."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AllRowsDummies":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return pd.get_dummies(X, columns=X.columns)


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
        ("features", FunctionTransformer(author_features)),
        ("encode", AllRowsDummies()),
        ("model", LogisticRegression()),
    ])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    train, held = frame.loc[~test], frame.loc[test]
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    prepare, model = pipeline[:-1], pipeline.steps[-1][1]
    features = prepare.fit_transform(pd.concat([train, held]).drop(columns=[TARGET]))
    fit_rows, held_rows = features.iloc[:len(train)], features.iloc[len(train):]
    model.fit(fit_rows, train[TARGET])
    probabilities = model.predict_proba(held_rows)
    metric = log_loss(held[TARGET], probabilities, labels=model.classes_)
    return RunResult(
        float(metric), held.index.to_numpy(), model.classes_[probabilities.argmax(axis=1)]
    )
