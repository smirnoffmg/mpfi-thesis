"""CES adapter: Kaggle kernel yazeedalsahouri03/tmdb-box-office-prediction (E70, 03.11.2026).

tmdb-box-office-prediction: the box-office revenue of a film. The notebook writes one
submission, submission.csv (cell 98), from a default RandomForestRegressor fitted on
every training row (cells 89, 95); that model is re-expressed here as a scikit-learn
Pipeline; the notebook is not executed. Cell numbers are those of
tmdb-box-office-prediction.ipynb.

  features — the author's preparation, which runs on train and test apart (each part
             with its own statistics, as written; only the top-name lists come from the
             training part):
             the eight JSON columns parsed with ast.literal_eval, gaps as {} (cells 1–2);
             every 0 anywhere in the part replaced by the part's mean budget, zeros
             included (cell 11 — this also turns zero runtimes into the mean budget;
             kept); empty genres, production_countries and spoken_languages replaced by
             the part's mode (cells 14, 24, 33), empty production_companies, Keywords and
             crew by the part's second most frequent value, empty cast by its third
             (cells 19, 37, 41, 45); counts of genres, companies, countries, languages,
             keywords, cast and crew (cells 15, 20, 25, 34, 38, 42, 46); 0/1 columns for
             the 15 genres, 30 companies, 25 countries and 30 languages most common in the
             training part, matched as substrings of the part's sorted names joined by
             spaces (cells 15, 20, 25, 34; kept from `fit`); release_date parsed into
             year, month and day (cell 29); runtime gaps filled with the part's mean
             (cell 31); the columns of cell 80 dropped; original_language label-encoded
             by a LabelEncoder fitted on the part itself (cells 82, 93: train and test are
             coded apart, so the same language gets different codes in the two parts —
             kept); budget/popularity and budget/runtime (cell 83).
  model    — RandomForestRegressor with defaults (cell 89), fitted on raw revenue of every
             training row; the author's forest is unseeded, here it gets the model seed
             (decision 01.11 (a)).

Patch shared with the E71 original (decision 02.11 (e), patches.md): cell 27 sets
release_date of test row 828 — the one gap of the competition's test — to the test's
mode; our holdout has 600 rows, so that line fails. It becomes "fill the gaps of
release_date in the test part with its mode", applied here to the predicted part only,
as the author does.

Not carried over: printouts and EDA plots (cells 3–6, 8, 12, 16–17, 21–22, 26, 35, 39,
43, 47–79, 81, 88, 90, 94, 97); the collection names of cell 9 (written to
belongs_to_collection, which cell 80 drops before any model sees it); the 70/30 split
and the comparison of seven regressors on it (cells 84–88: the split is unseeded and
feeds no final model); the submission file (cells 96, 98); the unused imports
(imblearn, matplotlib, seaborn and the other estimators).

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
RMSLE of revenue — the competition's metric; the author prints MSE, R², RSE and RMSE
only for the 70/30 comparison, not for the submitted model. Predictions are revenue.

Data: the competition's training frame as check-data built it (E65), cached as
<data_dir>/frame.parquet on first load.
"""

import ast
from collections import Counter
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

NAME = "yazeedalsahouri03/tmdb-box-office-prediction"
COMPETITION = "tmdb-box-office-prediction"
TASK = "regression"
TARGET = "revenue"
METRIC = "rmsle"
MSS_COLUMNS = ("production_companies", "cast", "budget")  # 20.10/4
SPLIT_SEED = kaggle.SPLIT_SEED

DICT_COLUMNS = ['belongs_to_collection', 'genres', 'production_companies',
                'production_countries', 'spoken_languages', 'Keywords', 'cast', 'crew']
COLUMNS_TO_DROP = ["all_genres", "all_languages", "all_countries", "all_production_companies", "id",
                   "belongs_to_collection", "genres", "homepage", "imdb_id", "status", "original_title",
                   "overview", "poster_path", "production_companies", "production_countries",
                   "release_date", "spoken_languages", "tagline", "title", "Keywords", "cast", "crew",
                   "release_day_name"]
# column, prefix of its 0/1 columns, joined-names column, count column, how many top names
TOPS = (
    ('genres', 'genre_', 'all_genres', 'genre_count', 15),
    ('production_companies', 'production_company_', 'all_production_companies', 'companies_count', 30),
    ('production_countries', 'production_country_', 'all_countries', 'countres_count', 25),
    ('spoken_languages', 'language_', 'all_languages', 'languages_count', 30),
)


def _names(column: pd.Series) -> list[list[str]]:
    return list(column.apply(lambda x: [i['name'] for i in x] if x != {} else []).values)


def _top(df: pd.DataFrame, column: str, n: int) -> list[str]:
    return [m[0] for m in Counter([i for j in _names(df[column]) for i in j]).most_common(n)]


def _fill_empty(df: pd.DataFrame, column: str, filler: Any, also_list: bool = False) -> None:
    if also_list:
        df[column] = df[column].apply(lambda x: filler if (x == {}) or (x == []) else x)
    else:
        df[column] = df[column].apply(lambda x: filler if x == {} else x)


def _one_hot_top(df: pd.DataFrame, column: str, prefix: str, joined: str, count: str,
                 top: list[str]) -> None:
    df[count] = df[column].apply(lambda x: len(x))
    df[joined] = df[column].apply(lambda x: ' '.join(sorted([i['name'] for i in x])) if x != {} else '')
    for g in top:
        df[prefix + g] = df[joined].apply(lambda x: 1 if g in x else 0)


def _author_part(X: pd.DataFrame, tops: dict[str, list[str]] | None, is_test: bool
                 ) -> tuple[pd.DataFrame, dict[str, list[str]]]:
    df = X.copy()
    for column in DICT_COLUMNS:
        df[column] = df[column].apply(lambda x: {} if pd.isna(x) else ast.literal_eval(x))
    df.replace(0, df["budget"].mean(), inplace=True)
    fitted: dict[str, list[str]] = {}

    def block(column: str) -> None:
        _, prefix, joined, count, n = next(t for t in TOPS if t[0] == column)
        top = _top(df, column, n) if tops is None else tops[column]
        fitted[column] = top
        _one_hot_top(df, column, prefix, joined, count, top)

    df["genres"] = df["genres"].apply(lambda x: df["genres"].mode()[0] if x == {} else x)
    block('genres')
    _fill_empty(df, "production_companies", df["production_companies"].value_counts().index.to_list()[1])
    block('production_companies')
    df["production_countries"] = df["production_countries"].apply(
        lambda x: df["production_countries"].mode()[0] if x == {} else x)
    block('production_countries')
    if is_test:
        df.loc[df["release_date"].isna(), "release_date"] = df["release_date"].mode()[0]
    df["release_date"] = pd.to_datetime(df["release_date"])
    df["release_year"] = df["release_date"].dt.year
    df["release_month"] = df["release_date"].dt.month
    df["release_day"] = df["release_date"].dt.day
    df["release_day_name"] = df["release_date"].dt.day_name()
    df["runtime"] = df["runtime"].fillna(df["runtime"].mean())
    df["spoken_languages"] = df["spoken_languages"].apply(
        lambda x: df["spoken_languages"].mode()[0] if x == {} else x)
    block('spoken_languages')
    _fill_empty(df, "Keywords", df["Keywords"].value_counts().index.to_list()[1])
    df["Keywords_count"] = df["Keywords"].apply(lambda x: len(x))
    _fill_empty(df, "cast", df["cast"].value_counts().index.to_list()[2], also_list=True)
    df["cast_count"] = df["cast"].apply(lambda x: len(x))
    _fill_empty(df, "crew", df["crew"].value_counts().index.to_list()[1])
    df["crew_count"] = df["crew"].apply(lambda x: len(x))
    df.drop(COLUMNS_TO_DROP, axis=1, inplace=True)
    df["original_language"] = LabelEncoder().fit_transform(df["original_language"])
    df['budget_to_popularity'] = df['budget'] / df['popularity']
    df['budget_to_runtime'] = df['budget'] / df['runtime']
    return df, fitted


class AuthorFeatures(BaseEstimator, TransformerMixin):
    """Cells 1–83 and 91–93 on one part; only the top-name lists of the training part are kept."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorFeatures":
        self.fit_transform(X, y)
        return self

    def fit_transform(self, X: pd.DataFrame, y: Any = None, **fit_params: Any) -> pd.DataFrame:
        df, self.tops_ = _author_part(X, None, is_test=False)
        return df

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return _author_part(X, self.tops_, is_test=True)[0]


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
                     ("model", RandomForestRegressor(random_state=0))])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    features = frame.drop(columns=[TARGET])
    pipeline.fit(features.loc[~test], frame.loc[~test, TARGET])
    predicted = pipeline.predict(features.loc[test])
    metric = np.sqrt(mean_squared_log_error(frame.loc[test, TARGET], np.clip(predicted, 0, None)))
    return RunResult(float(metric), frame.index[test].to_numpy(), predicted)
