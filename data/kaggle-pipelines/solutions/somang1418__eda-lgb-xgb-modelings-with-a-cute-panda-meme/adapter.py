"""CES adapter: Kaggle kernel somang1418/eda-lgb-xgb-modelings-with-a-cute-panda-meme (E70, 05.11.2026).

tmdb-box-office-prediction: a film's box-office revenue, scored by RMSLE. The notebook's
last submission (blend_lgb_xgb.csv, cell 94; 21.10/1) re-expressed as a scikit-learn
Pipeline; the notebook is not executed. Cell numbers are those of the .ipynb in original/.

  features — the author's feature code, kept as written, on each part apart (train and
             test are separate frames in the notebook):
             cell 19   hand-typed budget corrections by id (from B H's kernel
                       zero92/stacking-xgb-lgbm-cat-new-variables): the train-id lines hit
                       rows of the training part only, the test-id lines rows of the holdout
                       only (Kaggle test ids, none of them in our frame), as in the notebook
                       where each list touches its own frame;
             cells 20, 23–25  date parts, years past 2019 moved back a century, gaps filled
                       with the training part's mode, day of week;
             cell 35   JSON columns parsed; cells 38, 42, 51, 57, 60, 64, 66, 69, 71, 74
                       counts and 0/1 flags for the most common collection, genres (15),
                       companies (30), countries (25), languages (30), keywords (30), cast
                       (30), cast characters (15), crew (30), crew jobs and departments (15),
                       genders of cast then crew (crew overwrites cast); the top lists come
                       from the training part (cells 41, 50, 56, 59, 62, 66, 69, 71, 74).
                       Kept as written: flags test substrings of the joined names; language
                       flags look for language names in a string of ISO codes; crew
                       "characters" use the cast's character list;
             cells 80, 81  logs of budget and popularity, ratios, flags (has_homepage is 1
                       when the homepage is missing; isTaglineNA compares text to 0 and is
                       always 0), word counts, and the by-year means, which the author
                       assigns by index alignment: row i gets the mean of year i, so only
                       rows numbered 1921–2017 of a part get a value (the holdout's 600 rows
                       none) — kept, each part numbered from 0 as the notebook reads it;
             cell 83   text columns dropped; id kept for the model, which drops it (cell 85).
  model    — cell 19 revenue corrections by id and cell 79 (revenue × 10^6 where budget
             > 1000 and revenue < 100) on the training target, then log1p (cell 85);
             KFold(5, shuffle, random_state 42) (cell 91); per fold LGBMRegressor (cells 86,
             90: num_leaves 40, min_data_in_leaf 15, max_depth 4, lr 0.01, feature and
             bagging fraction 0.9, bagging_freq 1, lambda_l1 0.2, up to 10000 trees,
             stopping after 200 on the fold's validation RMSE; cell 92) and xgb.train
             (eta 0.01, depth 6, min_child_weight 3, subsample and colsample 0.8, up to 10000
             rounds, stopping after 200; cell 93); fold predictions averaged, then the
             blend expm1((lgb + xgb) / 2) of cell 94.

Seeds: the run's model seed replaces the author's bagging_seed 11 and xgboost seed 11 and
LightGBM's library default seeds (seed); the fold seed 42 stays fixed as the author set it.

Not carried over: EDA, plots and word clouds (cells 10–17, 22, 27–33, 37, 39, 41, 43–48,
50, 52–56, 59, 62–63, 67, 72, 76–78; the top lists they compute are taken), the csv dump
(cell 82), the single LightGBM on an unseeded 80/20 split shown with eli5 (cells 85–86;
it feeds nothing into a submission), the commented-out search (cell 88), out-of-fold
scores and feature importance (cell 91), the lgb.csv and xgb.csv submissions (cell 94).

Behaviour on today's libraries (20.10/7), the same as the E71 check gives the original:
LightGBM 4 takes early stopping as a callback; xgboost 3 predicts the best iteration by
iteration_range and refuses inf, which the author's ratios produce (year / log_budget at
budget 0), so its matrices carry ±float32 max instead (`_finite`); LightGBM's stay as they
are. The mode fill of cell 24 is a no-op under pandas 3 Copy-on-Write in the
original, here a fill; no release date is missing in either part, so both agree.

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), RMSLE of the
predicted revenue (negative predictions clipped at 0, as compare.py scores them).
"""

import ast
import os
from collections import Counter
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin
from sklearn.metrics import mean_squared_log_error
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "somang1418/eda-lgb-xgb-modelings-with-a-cute-panda-meme"
COMPETITION = "tmdb-box-office-prediction"
TASK = "regression"
TARGET = "revenue"
METRIC = "rmsle"
MSS_COLUMNS = ("production_companies", "cast", "budget")  # 20.10/4
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))

TRAIN_BUDGET = {90: 30000000, 118: 60000000, 149: 18000000, 464: 20000000, 470: 13000000,
                513: 930000, 797: 8000000, 819: 90000000, 850: 90000000, 1112: 7500000,
                1131: 4300000, 1359: 10000000, 1542: 15800000, 1571: 4000000, 1714: 46000000,
                1721: 17500000, 2268: 17500000, 2602: 31000000, 2612: 15000000, 2696: 10000000,
                2801: 10000000}
TRAIN_REVENUE = {16: 192864, 313: 12000000, 451: 12000000, 1865: 25000000, 2491: 6800000}
TEST_BUDGET = {3889: 15000000, 6733: 5000000, 3197: 8000000, 6683: 50000000, 5704: 4300000,
               6109: 281756, 7242: 10000000, 7021: 17540562, 5591: 4000000, 4282: 20000000}
DICT_COLUMNS = ['belongs_to_collection', 'genres', 'production_companies',
                'production_countries', 'spoken_languages', 'Keywords', 'cast', 'crew']
DROP_COLUMNS_83 = ['homepage', 'imdb_id', 'poster_path', 'status', 'title', 'release_date', 'tagline',
                   'overview', 'original_title', 'all_genres', 'all_cast', 'original_language',
                   'collection_name', 'all_crew']
LGB_PARAMS = {'num_leaves': 40, 'min_data_in_leaf': 15, 'objective': 'regression', 'max_depth': 4,
              'learning_rate': 0.01, "boosting": "gbdt", "feature_fraction": 0.9, "bagging_freq": 1,
              "bagging_fraction": 0.9, "metric": 'rmse', "lambda_l1": 0.2, "verbosity": -1}
XGB_PARAMS = {'eta': 0.01, 'objective': 'reg:linear', 'max_depth': 6, 'min_child_weight': 3,
              'subsample': 0.8, 'colsample_bytree': 0.8, 'eval_metric': 'rmse', 'silent': True}


def _finite(values: np.ndarray) -> np.ndarray:
    # xgboost >= 1.x refuses inf (budget 0 gives year / log_budget = inf); the author's
    # xgboost took it as a value above every finite one, which float32 max keeps.
    big = float(np.finfo(np.float32).max)
    return np.nan_to_num(values, nan=np.nan, posinf=big, neginf=-big)


def _names(series: pd.Series, key: str = 'name') -> list[list[Any]]:
    return list(series.apply(lambda x: [i[key] for i in x] if x != {} else []).values)


def _top(lists: list[list[Any]], n: int | None) -> list[Any]:
    return [m[0] for m in Counter([i for j in lists for i in j]).most_common(n)]


def _joined(series: pd.Series, key: str = 'name') -> pd.Series:
    return series.apply(lambda x: ' '.join(sorted([i[key] for i in x])) if x != {} else '')


def _parse(X: pd.DataFrame) -> pd.DataFrame:
    df = X.copy()
    for column in DICT_COLUMNS:
        df[column] = df[column].apply(lambda x: {} if pd.isna(x) else ast.literal_eval(x))
    return df


def _date_parts(df: pd.DataFrame) -> pd.DataFrame:
    df['release_date'] = pd.to_datetime(df['release_date'])
    df['release_year'] = df['release_date'].dt.year
    df['release_month'] = df['release_date'].dt.month
    df['release_day'] = df['release_date'].dt.day
    df['release_quarter'] = df['release_date'].dt.quarter
    df = df.drop(columns=['release_date'])
    df['release_year'] = np.where(df['release_year'] > 2019, df['release_year'] - 100, df['release_year'])
    return df


def _date_together(df: pd.DataFrame, fills: dict[str, Any]) -> pd.DataFrame:
    for k, fill in fills.items():
        df[k] = df[k].fillna(value=fill)
    year = df["release_year"].astype(int).copy().astype(str)
    month = df['release_month'].astype(int).copy().astype(str)
    day = df['release_day'].astype(int).copy().astype(str)
    df["release_date"] = month.str.cat(day.str.cat(year, sep="/"), sep="/")
    df['release_date'] = pd.to_datetime(df['release_date'], format="%m/%d/%Y")
    df['release_dow'] = df['release_date'].dt.dayofweek
    return df


def _flags(df: pd.DataFrame, joined: str, prefix: str, top: list[Any]) -> pd.DataFrame:
    for g in top:
        df[prefix + g] = df[joined].apply(lambda x: 1 if g in x else 0)
    return df


def _prepare(df: pd.DataFrame) -> pd.DataFrame:
    df['_budget_runtime_ratio'] = df['budget'] / df['runtime']
    df['_budget_popularity_ratio'] = df['budget'] / df['popularity']
    df['_budget_year_ratio'] = df['budget'] / (df['release_year'] * df['release_year'])
    df['_releaseYear_popularity_ratio'] = df['release_year'] / df['popularity']
    df['_releaseYear_popularity_ratio2'] = df['popularity'] / df['release_year']
    df['_year_to_log_budget'] = df['release_year'] / df['log_budget']
    df['_year_to_log_popularity'] = df['release_year'] / df['log_popularity']
    df['has_homepage'] = 0
    df.loc[pd.isnull(df['homepage']), "has_homepage"] = 1
    df['isTaglineNA'] = 0
    df.loc[df['tagline'] == 0, "isTaglineNA"] = 1
    df['isTitleDifferent'] = 1
    df.loc[df['original_title'] == df['title'], "isTitleDifferent"] = 0
    df['isMovieReleased'] = 1
    df.loc[df['status'] != "Released", "isMovieReleased"] = 0
    df['original_title_letter_count'] = df['original_title'].str.len()
    df['original_title_word_count'] = df['original_title'].str.split().str.len()
    df['title_word_count'] = df['title'].str.split().str.len()
    df['overview_word_count'] = df['overview'].str.split().str.len()
    df['tagline_word_count'] = df['tagline'].str.split().str.len()
    # Index alignment, as the author wrote it: row i gets the mean of year i.
    df['meanruntimeByYear'] = df.groupby("release_year")["runtime"].aggregate('mean')
    df['meanPopularityByYear'] = df.groupby("release_year")["popularity"].aggregate('mean')
    df['meanBudgetByYear'] = df.groupby("release_year")["budget"].aggregate('mean')
    return df


class AuthorFeatures(BaseEstimator, TransformerMixin):
    """Cells 19–83 on one part; the top lists and the mode fill come from the training part."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorFeatures":
        self.train_ids_ = set(X['id'])
        df = _parse(X.reset_index(drop=True))
        dates = _date_parts(df[['release_date']].copy())
        self.fills_ = {k: dates[k].mode()[0] for k in ('release_year', 'release_month', 'release_day')}
        self.top_genres_ = _top(_names(df['genres']), 15)
        self.top_companies_ = _top(_names(df['production_companies']), 30)
        self.top_countries_ = _top(_names(df['production_countries']), 25)
        self.top_languages_ = _top(_names(df['spoken_languages']), 30)
        self.top_keywords_ = _top(_names(df['Keywords']), 30)
        self.top_cast_names_ = _top(_names(df['cast']), 30)
        self.top_cast_characters_ = _top(_names(df['cast'], 'character'), 15)
        self.top_crew_names_ = _top(_names(df['crew']), 30)
        self.top_crew_jobs_ = _top(_names(df['crew'], 'job'), 15)
        self.top_crew_departments_ = _top(_names(df['crew'], 'department'), 15)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.reset_index(drop=True).copy()
        in_train = df['id'].isin(self.train_ids_)
        for ids, budgets in ((in_train, TRAIN_BUDGET), (~in_train, TEST_BUDGET)):
            for k, v in budgets.items():
                df.loc[ids & (df['id'] == k), 'budget'] = v
        df = _date_together(_date_parts(df), self.fills_)
        df = _parse(df)
        df['collection_name'] = df['belongs_to_collection'].apply(lambda x: x[0]['name'] if x != {} else 0)
        df['has_collection'] = df['belongs_to_collection'].apply(lambda x: len(x) if x != {} else 0)
        df = df.drop(['belongs_to_collection'], axis=1)

        df['num_genres'] = df['genres'].apply(lambda x: len(x) if x != {} else 0)
        df['all_genres'] = _joined(df['genres'])
        df = _flags(df, 'all_genres', 'genre_', self.top_genres_)
        df = df.drop(['genres'], axis=1)

        df['num_companies'] = df['production_companies'].apply(lambda x: len(x) if x != {} else 0)
        df['all_production_companies'] = _joined(df['production_companies'])
        df = _flags(df, 'all_production_companies', 'production_company_', self.top_companies_)
        df = df.drop(['production_companies', 'all_production_companies'], axis=1)

        df['num_countries'] = df['production_countries'].apply(lambda x: len(x) if x != {} else 0)
        df['all_countries'] = _joined(df['production_countries'])
        df = _flags(df, 'all_countries', 'production_country_', self.top_countries_)
        df = df.drop(['production_countries', 'all_countries'], axis=1)

        df['num_languages'] = df['spoken_languages'].apply(lambda x: len(x) if x != {} else 0)
        df['all_languages'] = _joined(df['spoken_languages'], 'iso_639_1')
        df = _flags(df, 'all_languages', 'language_', self.top_languages_)
        df = df.drop(['spoken_languages', 'all_languages'], axis=1)

        df['num_Keywords'] = df['Keywords'].apply(lambda x: len(x) if x != {} else 0)
        df['all_Keywords'] = _joined(df['Keywords'])
        df = _flags(df, 'all_Keywords', 'keyword_', self.top_keywords_)
        df = df.drop(['Keywords', 'all_Keywords'], axis=1)

        df['num_cast'] = df['cast'].apply(lambda x: len(x) if x != {} else 0)
        df['all_cast'] = _joined(df['cast'])
        df = _flags(df, 'all_cast', 'cast_name_', self.top_cast_names_)

        for gender in (0, 1, 2):
            df[f'genders_{gender}'] = df['cast'].apply(lambda x: sum([1 for i in x if i['gender'] == gender]))
        for g in self.top_cast_characters_:
            df['cast_character_' + g] = df['cast'].apply(lambda x: 1 if g in str(x) else 0)
        df = df.drop(['cast'], axis=1)

        df['num_crew'] = df['crew'].apply(lambda x: len(x) if x != {} else 0)
        df['all_crew'] = _joined(df['crew'])
        df = _flags(df, 'all_crew', 'crew_name_', self.top_crew_names_)

        for gender in (0, 1, 2):
            df[f'genders_{gender}'] = df['crew'].apply(lambda x: sum([1 for i in x if i['gender'] == gender]))
        for g in self.top_cast_characters_:
            df['crew_character_' + g] = df['crew'].apply(lambda x: 1 if g in str(x) else 0)
        for j in self.top_crew_jobs_:
            df['jobs_' + j] = df['crew'].apply(lambda x: sum([1 for i in x if i['job'] == j]))
        for j in self.top_crew_departments_:
            df['departments_' + j] = df['crew'].apply(lambda x: sum([1 for i in x if i['department'] == j]))
        df = df.drop(['crew'], axis=1)

        df['log_budget'] = np.log1p(df['budget'])
        df['log_popularity'] = np.log1p(df['popularity'])
        df = _prepare(df)
        return df.drop(DROP_COLUMNS_83, axis=1)


class FoldBlend(RegressorMixin, BaseEstimator):
    """Cells 79, 85, 91–94: five-fold LightGBM and xgboost on log revenue, blended."""

    def __init__(self, n_fold: int = 5, fold_seed: int = 42, random_state: int = 0) -> None:
        self.n_fold = n_fold
        self.fold_seed = fold_seed
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y: Any) -> "FoldBlend":
        revenue = pd.Series(np.asarray(y), index=X.index).astype(np.int64)
        for k, v in TRAIN_REVENUE.items():
            revenue[X['id'] == k] = v
        power_six = X.id[X.budget > 1000][revenue < 100]
        for k in power_six:
            revenue[X['id'] == k] = revenue[X['id'] == k] * 1000000
        features = X.drop(['id'], axis=1)
        target = np.log1p(revenue).reset_index(drop=True)
        values = features.values
        folds = KFold(n_splits=self.n_fold, shuffle=True, random_state=self.fold_seed)
        lgb_params = {**LGB_PARAMS, "bagging_seed": self.random_state, "seed": self.random_state}
        xgb_params = {**XGB_PARAMS, 'seed': self.random_state, 'nthread': N_JOBS}
        self.lgb_models_, self.xgb_models_ = [], []
        for train_index, valid_index in folds.split(features):
            X_train, X_valid = values[train_index], values[valid_index]
            y_train, y_valid = target[train_index], target[valid_index]
            model = lgb.LGBMRegressor(**lgb_params, n_estimators=10000, nthread=N_JOBS, n_jobs=-1)
            model.fit(X_train, y_train, eval_set=[(X_train, y_train), (X_valid, y_valid)],
                      eval_metric='rmse', callbacks=[lgb.early_stopping(200, verbose=False)])
            self.lgb_models_.append(model)
            train_data = xgb.DMatrix(data=_finite(X_train), label=y_train)
            valid_data = xgb.DMatrix(data=_finite(X_valid), label=y_valid)
            watchlist = [(train_data, 'train'), (valid_data, 'valid_data')]
            booster = xgb.train(dtrain=train_data, num_boost_round=10000, evals=watchlist,
                                early_stopping_rounds=200, verbose_eval=False, params=xgb_params)
            self.xgb_models_.append(booster)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        values = X.drop(['id'], axis=1).values
        prediction_lgb = np.zeros(len(values))
        prediction_xgb = np.zeros(len(values))
        for model in self.lgb_models_:
            prediction_lgb += model.predict(values, num_iteration=model.best_iteration_)
        for booster in self.xgb_models_:
            prediction_xgb += booster.predict(xgb.DMatrix(_finite(values)),
                                              iteration_range=(0, booster.best_iteration + 1))
        prediction_lgb /= self.n_fold
        prediction_xgb /= self.n_fold
        return np.expm1((prediction_lgb + prediction_xgb) / 2)


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    return Pipeline([("features", AuthorFeatures()), ("model", FoldBlend())])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    features = frame.drop(columns=[TARGET])
    pipeline.fit(features.loc[~test], frame.loc[~test, TARGET].to_numpy())
    predicted = pipeline.predict(features.loc[test])
    truth = frame.loc[test, TARGET].to_numpy()
    metric = float(np.sqrt(mean_squared_log_error(truth, np.clip(predicted, 0, None))))
    return RunResult(metric, frame.index[test].to_numpy(), predicted)
