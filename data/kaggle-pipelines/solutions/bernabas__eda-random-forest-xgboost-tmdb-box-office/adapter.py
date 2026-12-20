"""CES adapter: Kaggle kernel bernabas/eda-random-forest-xgboost-tmdb-box-office (E70, 01.11.2026).

tmdb-box-office-prediction: the box-office revenue of a film. The notebook writes one
submission, submission.csv (cell 47), from the final random forest (cells 44–46); that
model is re-expressed here as a scikit-learn Pipeline; the notebook is not executed. Cell
numbers are those of eda-random-forest-xgboost-tmdb-box-office.ipynb.

  features — the author's preparation, applied to each part on its own, as the author
             does to train and test apart: gaps in genres, original_language,
             spoken_languages, status, production_countries, production_companies, cast
             and crew become "none" (cell 10); gaps in runtime get the mean runtime of
             the training part, in both parts (cell 11, kept from `fit`); release_date
             parsed as %m/%d/%y into year, weekday and month, years after 2019 moved back
             a century (cells 13, 15); genres, spoken_languages, cast and crew turned from
             their JSON lists into the sorted names joined by commas, through the
             author's eval-based get_dictionary (cells 25–26), and counted by commas + 1
             (cell 27); status, original_language, production_companies and
             production_countries replaced by category codes of the part they are in
             (cell 28: train and test are coded apart, so the same company gets
             different codes in the two parts — kept); zero budget and zero runtime
             replaced by the mean of the part's own column, zeros included (cell 29,
             the test mean for test rows — kept); the 14 columns of feature_names in the
             author's order (cells 32, 44).
  model    — RandomForestRegressor with defaults and random_state 1 (cell 45), fitted on
             log(revenue) of every training row (cells 17, 30, 45); its predictions are
             log revenue, which the author writes as the submission's revenue without
             taking exp (cells 46–47) — kept, the predictions are on the log scale.

The author fills the one missing release_date of the competition's test by hand with
5/1/00 (cell 9). Here that fill is applied to the rows of any part, since the training
part has no gap there and the cell would otherwise fail on a disturbed frame.

Seeds: the run's model seed is the forest's random_state; the author's run is seed 1.

Not carried over: head/info printouts and missing-value plots (cells 3, 5–8, 14), EDA plots
(cells 17–21, except the log of the target), the JSON preview (cell 24), the 80/20
validation split with its random forest and XGBoost, their MAE and feature importances
(cells 31, 34–42: the author chose the forest on that MAE, cell 44, and the split does
not feed the final model), the submission file (cell 47), the unused imports (seaborn,
matplotlib, missingno, xgboost, permutation_importance, preprocessing).

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric MAE
of log revenue — the author's own measure (cells 36, 41), on the scale the model
predicts and the author submits; the competition's RMSLE would score the log values as
revenue. Predictions are log revenue.

Data: the competition's training frame as check-data built it (E65), cached as
<data_dir>/frame.parquet on first load.
"""

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.pipeline import Pipeline

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "bernabas/eda-random-forest-xgboost-tmdb-box-office"
COMPETITION = "tmdb-box-office-prediction"
TASK = "regression"
TARGET = "revenue"
METRIC = "mae"
MSS_COLUMNS = ("production_companies", "cast", "budget")  # 20.10/4
SPLIT_SEED = kaggle.SPLIT_SEED

NOMINAL = ['genres', 'original_language', 'spoken_languages', 'status', 'production_countries',
           'production_companies', 'cast', 'crew']
JSON_NAMES = ['genres', 'spoken_languages', 'cast', 'crew']
CODED = ['status', 'original_language', 'production_companies', 'production_countries']
FEATURE_NAMES = ['release_year', 'release_day', 'release_month', 'status', 'original_language',
                 'budget', 'popularity', 'genres_count', 'production_companies', 'production_countries',
                 'spoken_languages_count', 'cast_count', 'crew_count', 'runtime']


def get_dictionary(s: Any) -> Any:
    try:
        d = eval(s)
    except:  # noqa: E722 — the author's bare except: "none" and other non-literals give {}
        d = {}
    return d


def fix_date(x: int) -> int:
    if x > 2019:
        return x - 100
    else:
        return x


class AuthorFeatures(BaseEstimator, TransformerMixin):
    """Cells 9–32 on one part; only the runtime mean of the training part is kept."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorFeatures":
        self.runtime_mean_ = X['runtime'].mean()
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()
        df.loc[df['release_date'].isnull() == True, 'release_date'] = '5/1/00'  # noqa: E712
        df[NOMINAL] = df[NOMINAL].fillna("none")
        df['runtime'] = df['runtime'].fillna(self.runtime_mean_)
        df['release_date'] = pd.to_datetime(df['release_date'], format='%m/%d/%y')
        df["release_year"] = pd.to_datetime(df["release_date"]).dt.year.astype(int)
        df["release_day"] = pd.to_datetime(df["release_date"]).dt.dayofweek.astype(int)
        df["release_month"] = pd.to_datetime(df["release_date"]).dt.month.astype(int)
        df['release_year'] = df['release_year'].apply(lambda x: fix_date(x))
        for column in JSON_NAMES:
            df[column] = df[column].map(
                lambda x: sorted([d['name'] for d in get_dictionary(x)])
            ).map(lambda x: ','.join(map(str, x)))
        for column in JSON_NAMES:
            df[column + '_count'] = df[column].str.count(',') + 1
        df[CODED] = df[CODED].astype('category')
        for column in CODED:
            df[column] = df[column].cat.codes
        df['budget'] = df['budget'].replace(0, df['budget'].mean())
        df['runtime'] = df['runtime'].replace(0, df['runtime'].mean())
        return df[FEATURE_NAMES]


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
    pipeline.fit(features.loc[~test], np.log(frame.loc[~test, TARGET]))
    predicted = pipeline.predict(features.loc[test])
    metric = mean_absolute_error(predicted, np.log(frame.loc[test, TARGET]))
    return RunResult(float(metric), frame.index[test].to_numpy(), predicted)
