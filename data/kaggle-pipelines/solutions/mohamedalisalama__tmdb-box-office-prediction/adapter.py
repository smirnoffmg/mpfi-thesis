"""CES adapter: Kaggle kernel mohamedalisalama/tmdb-box-office-prediction (E70, 03.11.2026).

tmdb-box-office-prediction: the box-office revenue of a film. The notebook writes one
submission, submission.csv (cell 129), from a RandomForestRegressor(random_state=1) on
three columns (cells 123–125); that model is re-expressed here as a scikit-learn
Pipeline; the notebook is not executed. Cell numbers are those of
tmdb-box-office-prediction.ipynb.

  rows     — training rows with budget below 100000 are dropped (cell 18; a filter on a
             feature of the training part only, the test keeps every row); cell 20 then
             adds the mean budget to budgets below 100000, of which none is left — a no-op.
             The filter is applied in `run` before the fit, as skooch/xgboost selects its
             heads of household there.
  features — log_budget = log1p(budget) (cell 22); runtime gaps filled with the mean
             runtime of the part itself and rounded (cell 80: train and test each with its
             own mean, as written; the training mean is taken after the filter of cell 18);
             popularity as it is. The model sees log_budget, popularity and runtime
             (cells 123–124, 128).
  model    — RandomForestRegressor with defaults and random_state 1 (cell 125), fitted on
             raw revenue of the kept training rows (cell 121); the model seed replaces 1,
             so the author's model is model seed 1.

Every other column the notebook builds (genre_Count, Has_En, num_production_companies,
is_use_preduction, release year/day/month, number_of_spoken_languages, size_of_cast;
cells 30–115) is never given to a model: the features of cell 123 are the three above.
Those cells are not carried over, nor the drops of unused columns (cells 12, 32, 34, 40,
42, 47, 52, 65, 89, 96, 98, 103, 105, 109, 114), get_dict (cell 10, used only for the
unused counts), printouts, EDA plots and the word cloud (cells 1–8, 14–16, 24–28, 36–37,
44–45, 49, 53–55, 58, 61, 66–67, 72, 74–76, 78–79, 81, 83, 86–87, 90, 92, 97, 100, 110,
112, 115, 117–119), the commented-out label encoder and split (cells 116, 122), the
in-sample MAE and R² of the forest (cells 125–126) and the submission file (cell 129).

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
RMSLE of revenue — the competition's metric; the author prints only MAE and R² on the
training rows themselves. Predictions are revenue.

Data: the competition's training frame as check-data built it (E65), cached as
<data_dir>/frame.parquet on first load.
"""

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_log_error
from sklearn.pipeline import Pipeline

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "mohamedalisalama/tmdb-box-office-prediction"
COMPETITION = "tmdb-box-office-prediction"
TASK = "regression"
TARGET = "revenue"
METRIC = "rmsle"
MSS_COLUMNS = ("production_companies", "cast", "budget")  # 20.10/4
SPLIT_SEED = kaggle.SPLIT_SEED

MIN_BUDGET = 100000
FEATURES = ['log_budget', 'popularity', "runtime"]


class AuthorFeatures(BaseEstimator, TransformerMixin):
    """Cells 22, 80 and 123 on one part; runtime gaps take the mean of the part they are in."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorFeatures":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()
        df['log_budget'] = np.log1p(df['budget'])
        df['runtime'] = df['runtime'].fillna(df['runtime'].mean()).round()
        return df[FEATURES]


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    return Pipeline([("features", AuthorFeatures()),
                     ("model", RandomForestRegressor(random_state=1))])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    features = frame.drop(columns=[TARGET])
    fit_rows = ~test & (frame['budget'] >= MIN_BUDGET).to_numpy()
    pipeline.fit(features.loc[fit_rows], frame.loc[fit_rows, TARGET])
    predicted = pipeline.predict(features.loc[test])
    metric = np.sqrt(mean_squared_log_error(frame.loc[test, TARGET], np.clip(predicted, 0, None)))
    return RunResult(float(metric), frame.index[test].to_numpy(), predicted)
