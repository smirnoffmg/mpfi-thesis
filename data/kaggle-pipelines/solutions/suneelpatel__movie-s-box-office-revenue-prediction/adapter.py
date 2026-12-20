"""CES adapter: Kaggle kernel suneelpatel/movie-s-box-office-revenue-prediction (E70, 03.11.2026).

tmdb-box-office-prediction: the box-office revenue of a film. The notebook writes one
submission, submission_RF.csv (cell 106), from the random forest fitted on all of train
(cells 102, 105); that model is re-expressed here as a scikit-learn Pipeline; the
notebook is not executed. Cell numbers are those of
movie-s-box-office-revenue-prediction.ipynb.

  features — the author's preparation, applied to each part on its own, as the author
             does to train and test apart (stateless, so the holdout is prepared from its
             own rows only): imdb_id and poster_path dropped (cell 18); has_homepage and
             collection flags for a present homepage and belongs_to_collection (cells
             20–23); original_language as 1 for en, 2 for zh, 0 otherwise (cell 32);
             num_genres, num_prod_companies, num_prod_countries, cast_count, crew_count,
             Keywords_count and spoken_count as the length of the eval'd JSON list, 0 for
             a gap (cells 38, 42, 45, 47, 51, 53, 58, 60, 63, 65, 79, 81, 88); overview,
             original_title, title, status and the JSON columns dropped (cells 43, 49, 54,
             55–56, 61, 66, 67, 78, 82, 89); release_day as the weekday of
             pd.to_datetime(release_date), gaps 0 (the author fills them only in test,
             cell 75; the training part has none, so the fill is applied to any part)
             (cells 72, 74–76); isTaglineNA, which is 1 where the tagline is present
             (cell 84, name kept); runtime gaps filled with the mean runtime of the part
             itself — the test mean for test rows, as the author does (cell 86, kept);
             budget as log1p (cell 95). Columns in the author's order: every remaining
             column but id and revenue (cells 97, 104).
  model    — RandomForestRegressor(max_depth=10, min_samples_split=5, n_estimators=500,
             random_state=10) (cell 102), fitted on log1p(revenue) of every training row
             (cells 97, 105); predictions are taken back with expm1 (cell 106).

Seeds: the run's model seed is the forest's random_state; the author's run is seed 10.

Not carried over: the input listing, head/info/describe printouts and every plot and
word cloud (cells 2, 6–10, 13–17, 26–30, 35–36, 39–40, 46, 48, 52, 59, 64, 69–70, 73,
77, 80, 90–94; the genre and revenue lists of cell 35 feed only plots); the 8-fold
cross-validated LinearRegression (cell 100) and the 10-fold cross-validated RMSE of the
forest (cell 102's cross_val_score): neither feeds the fitted model; the submission file
(cell 106); unused imports (MinMaxScaler, KFold, OrderedDict, WordCloud).

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
RMSLE of revenue — the competition's metric and the author's own measure (RMSE of
log1p(revenue) in cells 100, 102). Predictions are revenue.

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

NAME = "suneelpatel/movie-s-box-office-revenue-prediction"
COMPETITION = "tmdb-box-office-prediction"
TASK = "regression"
TARGET = "revenue"
METRIC = "rmsle"
MSS_COLUMNS = ("production_companies", "cast", "budget")  # 20.10/4
SPLIT_SEED = kaggle.SPLIT_SEED

COUNTED = [('genres', 'num_genres'), ('production_companies', 'num_prod_companies'),
           ('production_countries', 'num_prod_countries'), ('cast', 'cast_count'),
           ('crew', 'crew_count'), ('Keywords', 'Keywords_count'),
           ('spoken_languages', 'spoken_count')]
DROPPED = ['imdb_id', 'poster_path', 'homepage', 'belongs_to_collection', 'genres',
           'production_companies', 'production_countries', 'overview', 'cast', 'crew',
           'original_title', 'release_date', 'status', 'Keywords', 'title', 'tagline',
           'spoken_languages']


def _count(column: pd.Series) -> list[int]:
    return [0 if pd.isnull(i) else len(eval(i)) for i in column]


class AuthorFeatures(BaseEstimator, TransformerMixin):
    """Cells 18–95 on one part, the same code for train and test."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorFeatures":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()
        df['has_homepage'] = 0
        df.loc[df['homepage'].isnull() == False, 'has_homepage'] = 1  # noqa: E712
        df['collection'] = 0
        df.loc[df['belongs_to_collection'].isnull() == False, 'collection'] = 1  # noqa: E712
        df['original_language'] = df['original_language'].apply(
            lambda x: 1 if x == 'en' else (2 if x == 'zh' else 0))
        for source, name in COUNTED[:5]:
            df[name] = _count(df[source])
        df['release_date'] = pd.to_datetime(df['release_date'])
        df['release_day'] = df['release_date'].dt.dayofweek
        df['release_day'] = df['release_day'].fillna(0)
        source, name = COUNTED[5]
        df[name] = _count(df[source])
        df['isTaglineNA'] = 0
        df.loc[df['tagline'].isnull() == False, 'isTaglineNA'] = 1  # noqa: E712
        df['runtime'] = df['runtime'].fillna(df['runtime'].mean())
        source, name = COUNTED[6]
        df[name] = _count(df[source])
        df = df.drop(columns=DROPPED)
        df['budget'] = np.log1p(df['budget'])
        return df[[c for c in df.columns if c not in ['revenue', 'id']]]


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
                     ("model", RandomForestRegressor(max_depth=10, min_samples_split=5,
                                                     random_state=10, n_estimators=500))])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    features = frame.drop(columns=[TARGET])
    pipeline.fit(features.loc[~test], np.log1p(frame.loc[~test, TARGET].to_numpy()))
    predicted = np.expm1(pipeline.predict(features.loc[test]))
    metric = np.sqrt(mean_squared_log_error(frame.loc[test, TARGET], predicted))
    return RunResult(float(metric), frame.index[test].to_numpy(), predicted)
