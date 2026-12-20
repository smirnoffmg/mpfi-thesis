"""CES adapter: Kaggle kernel karansehgal13/random-forest-regressor-for-tmdb-b-o-prediction (E70, 03.11.2026).

tmdb-box-office-prediction: a film's worldwide box-office revenue. The notebook's random
forest re-expressed as a scikit-learn Pipeline; the notebook is not executed. Cell
numbers are those of random-forest-regressor-for-tmdb-b-o-prediction.ipynb.

  encode   — original_language and runtime label encoded by LabelEncoder (cell 17), each
             part on its own: the author fits the encoder on train and again on test, so
             the codes of the two parts need not agree — kept. Here the step learns
             nothing in fit and encodes whatever rows it transforms, which is what the
             author's two fit_transform calls do. runtime's gaps get a code of their own
             (LabelEncoder sorts NaN last), so the fillna of cell 20 finds nothing — kept.
             The features are budget, original_language, popularity, runtime (cells 27, 37).
  model    — RandomForestRegressor(random_state=1), library defaults otherwise (cell 3),
             fitted on the raw revenue (cells 25, 31).

Not carried over: the summaries and printouts (cells 7–15, 19, 21, 22), the training-set
MAE (cells 33, 35), the submission file (cell 38) and the plots (cells 39–53).

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
RMSLE, as the competition scores it; predictions are the revenues.

Data: the competition's training frame as check-data built it (E65), cached as
<data_dir>/frame.parquet on first load.
"""

import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_log_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "karansehgal13/random-forest-regressor-for-tmdb-b-o-prediction"
COMPETITION = "tmdb-box-office-prediction"
TASK = "regression"
TARGET = "revenue"
METRIC = "rmsle"
MSS_COLUMNS = ("production_companies", "cast", "budget")  # 20.10/4
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))
FEATURES = ["budget", "original_language", "popularity", "runtime"]
ENCODED = ["original_language", "runtime"]


class EncodeEachPart(BaseEstimator, TransformerMixin):
    """Cell 17: a LabelEncoder fitted anew on every part it is given."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "EncodeEachPart":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = X[FEATURES].copy()
        for column in ENCODED:
            out[column] = LabelEncoder().fit_transform(out[column])
        return out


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
        ("encode", EncodeEachPart()),
        ("model", RandomForestRegressor(random_state=1, n_jobs=N_JOBS)),
    ])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    features = frame.drop(columns=[TARGET])
    pipeline.fit(features.loc[~test], frame.loc[~test, TARGET])
    predicted = pipeline.predict(features.loc[test])
    metric = np.sqrt(mean_squared_log_error(frame.loc[test, TARGET], np.clip(predicted, 0, None)))
    return RunResult(float(metric), frame.index[test].to_numpy(), predicted)
