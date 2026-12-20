"""CES adapter: Kaggle kernel potterxu/dog-and-cat (E70, 01.11.2026).

shelter-animal-outcomes: the outcome of an animal leaving the shelter (five classes),
scored by multiclass log loss. The notebook's random forest re-expressed as a
scikit-learn Pipeline; the notebook is not executed. Cell numbers are those of
dog-and-cat.ipynb.

  features — the author's etl (cells 6–12, 14), kept as written: the seven columns of
             cell 6; DateTime parsed (cell 7); Name gaps filled with "None" (cell 9);
             year, month, day, day of week and hour; AgeuponOutcome gaps "-1",
             SexuponOutcome gaps "Unknown"; first word of the first and of the second
             colour, first and second breed, the "Mix" flag; one-hot columns of
             AnimalType and of these twelve columns (pd.get_dummies), then one 0/1 column
             for each of the 400 most frequent names (cell 11). Like the author's
             concatenation of train and test (cell 7), the dummies and the name list are
             taken over every row at once: the training part first, the holdout after.
             `d.drop(["Name"])` (cell 11) discards its result and so is left out.
  model    — RandomForestClassifier(n_estimators=1000, max_depth=50, random_state=234)
             (cell 16), fitted on the label-encoded outcome (cell 15; the forest's own
             class encoding is the same sorted order); the last submission takes its
             predict_proba (cell 21, written by cells 22–23).

min_samples_split: the author writes 1; scikit-learn since 0.18 and today refuses an
integer below 2, and a node of one row can never be split (the tree takes
max(min_samples_split, 2 * min_samples_leaf) = 2 either way), so it is 2 here and in
the E71 run of the original (20.10/7).

Not carried over: the file listing, info and value counts (cells 0, 2–5, 8, 10, 13), the
FeatureHasher that is built and never applied (cell 9), the logistic regression that is
overwritten before fitting and the training-set error count (cell 16), the XGBoost
booster of cell 17 and its submission (cell 20), which cell 21 overwrites with the
forest's before the file is written (21.10/1: the last submission), and the
submission file itself.

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
multiclass log loss; predictions are the class of highest probability.
"""

import os
import re
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import log_loss
from sklearn.pipeline import Pipeline

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "potterxu/dog-and-cat"
COMPETITION = "shelter-animal-outcomes"
TASK = "multiclass"
TARGET = "OutcomeType"
METRIC = "mlogloss"
MSS_COLUMNS = ("DateTime", "Name", "SexuponOutcome")  # 20.10/4
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))
COLUMNS = ["Name", "DateTime", "AnimalType", "SexuponOutcome", "AgeuponOutcome", "Breed", "Color"]
N_NAMES = 400


def etl(data: pd.DataFrame, fre_name: pd.Index) -> pd.DataFrame:
    data["year"] = data.DateTime.dt.year
    data["month"] = data.DateTime.dt.month
    data["day"] = data.DateTime.dt.day
    data["dayofweek"] = data.DateTime.dt.dayofweek
    data["hour"] = data.DateTime.dt.hour

    data["AgeuponOutcome"] = data.AgeuponOutcome.fillna("-1")
    data["SexuponOutcome"] = data.SexuponOutcome.fillna("Unknown")
    data["color"] = data.Color.apply(lambda e: e.split("/")[0].split(" ")[0])
    data["color1"] = data.Color.apply(lambda e: re.split("/", e)[1].split(" ")[0]
                                      if len(re.split("/", e)) > 1 else "None")
    data["breed"] = data.Breed.apply(lambda e: e.split("/")[0])
    data["breed1"] = data.Breed.apply(lambda e: re.split("/", e)[1]
                                      if len(re.split("/", e)) > 1 else "None")
    data["is_mix"] = data.Breed.apply(lambda e: '1' if "Mix" in e else '0')
    cols = ["year", "month", "day", "dayofweek", "hour", "AgeuponOutcome", "SexuponOutcome", "color",
            "color1", "breed", "breed1", "is_mix"]
    d = pd.get_dummies(data.AnimalType, prefix="AnimalType")
    for col in cols:
        d = pd.concat([d, pd.get_dummies(data[col], prefix=col)], axis=1)
    for name in fre_name:
        d[name] = data.Name.apply(lambda e: 1 if e == name else 0)
    return d


class AuthorFeatures(BaseEstimator, TransformerMixin):
    """Cells 6–12 over every row given at once, as the author's train/test concatenation."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorFeatures":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        data = X[COLUMNS].copy()
        data.DateTime = pd.to_datetime(data.DateTime)
        data["Name"] = data["Name"].fillna("None")
        fre_name = data["Name"].value_counts().index[0:N_NAMES]
        return etl(data, fre_name)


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
        ("model", RandomForestClassifier(n_estimators=1000, max_depth=50, min_samples_split=2,
                                         random_state=234, n_jobs=N_JOBS)),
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
