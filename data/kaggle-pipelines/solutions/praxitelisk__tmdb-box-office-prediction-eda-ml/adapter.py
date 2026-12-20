"""CES adapter: Kaggle kernel praxitelisk/tmdb-box-office-prediction-eda-ml (E70, 06.11.2026).

tmdb-box-office-prediction: the worldwide revenue of a film. The notebook's last
submission re-expressed as a scikit-learn Pipeline; the notebook is not executed. Cell
numbers are those of tmdb-box-office-prediction-eda-ml.ipynb.

The notebook writes 28 submission files (cell 229) and names none as chosen; by 21.10/1
the last one is carried over: "Blend 19", blend_xgb_fs_tuned_lgb.csv, the mean of the
tuned XGBoost and the tuned LightGBM on their selected features (cell 227).

  features — the author's feature code over the training part and the holdout as the
             two frames of the notebook, each with its own 0..n-1 index as read from
             csv (cells 20–167): log revenue (20); title, overview and tagline lengths
             (24, 28, 31); log budget (33); genre lists, genre flags and their count
             (35–39); English or not (44); production companies (46–50): the author
             assigns the TEST frame's companies to the training frame (cell 46, line 8),
             aligned by index, so training row i gets holdout row i's companies and rows
             past the holdout's length get none ('nan'); the training part's own
             companies never reach the model — kept; production countries (52–54); log
             popularity (56); runtime filled by each frame's own mode (58); release date
             filled by each frame's own mode, parsed '%m/%d/%y', month, season, year, day
             of week, week of year (60); top 10 actors, keywords, directors and
             "producers" by the sum of the training revenue over the films they appear
             in (72–98; the producer flags search the directors' pattern, as written);
             cast and crew counts by gender and department and their logs (80–124);
             has_collection, has_homepage, has_tag (132–136); top 10 genres (with the
             author's isTopGenre_Other of the last one), countries and companies by
             (number of films, median training revenue) (140–167); the 104 columns of
             cell 172. Fitted on every row at once, training part first (`first_part`).
  model    — on the 70 % of the training part that train_test_split(random_state=42)
             keeps (cells 178, 212, 221), the blend of cell 227 "Blend 19":
             * XGBoost: the last of five KFold (no shuffle) XGBRegressor(10000 trees,
               early stopping 1000 on rmse) of cell 180 picks features by
               SelectFromModel(threshold 0.005, max_features 200) (cell 209);
               BayesSearchCV (12 points, 5 shuffled folds with random_state 42) over the
               author's XGBoost space on them (cells 182, 214); five KFold boosters with
               the best point and 10000 trees, early stopping 1000 (cell 216); mean of
               the five, expm1.
             * LightGBM: the last of five KFold LGBMRegressor(20000 trees, early stopping
               1000) of cell 201 picks features the same way (cell 218); BayesSearchCV
               over the author's LightGBM space on ALL features (cell 203, result_lgbm;
               cell 225 reads that result, not the one of cell 223 — kept); five KFold
               boosters with its best point, bagging_freq 1, bagging_seed 11, 20000
               trees, early stopping 1000 on the selected features (cell 225); mean of
               the five, expm1.
             * 0.5 · XGBoost + 0.5 · LightGBM (cell 227).

Seeds: the author seeds the boosters, the searches' estimators and the searches with 42
and leaves LightGBM on its library defaults (data_random_seed 1, feature_fraction_seed 2,
bagging_seed 3, drop_seed 4, objective_seed 5, extra_seed 6), so no single seed replays
the author's run. The run's model seed s is therefore an offset: 42 + s for the author's
seeds, default + s for each LightGBM seed; seed 0 is the author's run. The 70/30 split
(42), the search folds (42) and the final LightGBM's bagging_seed 11 stay as the author
fixed them.

Not carried over (none of it reaches Blend 19): EDA, plots and word clouds; the first
four folds of cells 180 and 201 (only their scores and other submissions use them); the
tuned XGBoost on all features (185); extra trees and random forests with their searches
(187–199); the LightGBM search on the selected features (223, unused); the other 27
submissions; the submission file.

Today's libraries (20.10/7), the same as the E71 check gives the original: KFold without
shuffle takes no random_state; xgboost takes early stopping and the metric on the
estimator; LightGBM takes them as callbacks; DataFrame.select(callable) became a column
list; the searches' status callback, which read cv_results_ during the search, is not
carried over (it only prints).

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
RMSLE (the competition's), predictions are revenues.
"""

import os
import re
from datetime import datetime
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin
from sklearn.feature_selection import SelectFromModel
from sklearn.metrics import mean_squared_log_error
from sklearn.model_selection import KFold, train_test_split
from sklearn.pipeline import Pipeline
from skopt import BayesSearchCV

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "praxitelisk/tmdb-box-office-prediction-eda-ml"
COMPETITION = "tmdb-box-office-prediction"
TASK = "regression"
TARGET = "revenue"
METRIC = "rmsle"
MSS_COLUMNS = ("production_companies", "cast", "budget")  # 20.10/4
# The settings live inside the blend; mpfi moves them by name (PPS).
MODEL_PARAMS = ("n_iter", "early_stopping_rounds")
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))
AUTHOR_SEED = 42
# LightGBM 4.7.0's own seeds when none is set (model_to_string of a default fit)
LGB_DEFAULT_SEEDS = {"data_random_seed": 1, "feature_fraction_seed": 2, "bagging_seed": 3,
                     "drop_seed": 4, "objective_seed": 5, "extra_seed": 6}

BASE_COLUMNS = ["log_budget", "log_popularity", "log_runtime", "day_of_week", "year", "month", "week_of_year", "season",
                "num_genres", "num_of_production_countries", "log_num_of_cast", "log_num_of_male_cast", "log_num_of_female_cast", "has_collection",
                "has_homepage", "has_tag", "is_english_language",
                "log_num_of_crew", "log_num_of_male_crew", "log_num_of_female_crew",
                "log_title_len", "log_overview_len", "log_tagline_len",
                "log_num_of_directors", "log_num_of_producers", "log_num_of_editors", "log_num_of_art_crew", "log_num_of_sound_crew",
                "log_num_of_costume_crew", "log_num_of_camera_crew", "log_num_of_visual_effects_crew", "log_num_of_lighting_crew",
                "log_num_of_other_crew"]
PREFIXES = ["isTopGenre_", "isTopProductionCompany_", "isTopProductionCountry_", "has_top_actor_",
            "has_top_keyword_", "has_top_director_", "has_top_producer_"]
# (column, pattern) of the counts of cells 80–120, in the author's order
COUNTS = [("num_of_cast", "cast", "name"), ("num_of_male_cast", "cast", "'gender': 2"),
          ("num_of_female_cast", "cast", "'gender': 1"), ("num_of_crew", "crew", "'job"),
          ("num_of_male_crew", "crew", "'gender': 2"), ("num_of_female_crew", "crew", "'gender': 1")]
CREW_COUNTS = [("num_of_directors", "Directing"), ("num_of_producers", "Production"),
               ("num_of_writers", "Writing"), ("num_of_editors", "Editing"), ("num_of_art_crew", "Art"),
               ("num_of_sound_crew", "Sound"), ("num_of_costume_crew", "Costume & Make-Up"),
               ("num_of_camera_crew", "\'department\': \'Camera\'"),
               ("num_of_visual_effects_crew", "\'department\': \'Visual Effects\'"),
               ("num_of_lighting_crew", "\'department\': \'Lighting\'"),
               ("num_of_other_crew", "\'department\': \'Crew\'")]
NAME_PATTERN = 'name\': \'\\w+\\s*\\w*'
DIRECTOR_PATTERN = 'Director\', \'name\': \'\\w+\\s*\\w*'
PRODUCER_PATTERN = 'Producer\', \'name\': \'\\w+\\s*\\w*'


def _genres(elem: Any) -> list[str]:
    string = str(elem)
    str1 = string.replace(']', '').replace('[', '').replace('{', '').replace('}', '').replace('\'', '').replace(' ', '').replace("name", "").replace("id", "").replace(":", "")
    return str1.split(",")[1::2]


def _companies(elem: Any) -> list[str]:
    string = str(elem)
    str1 = string.replace(']', '').replace('[', '').replace('{', '').replace('}', '').replace(' ', '').replace("name", "").replace("id", "").replace(":", "").replace("\'", "")
    return str1.split(",")[0::2]


def _countries(elem: Any) -> list[str]:
    string = str(elem)
    str1 = string.replace(']', '').replace('[', '').replace('{', '').replace('}', '').replace(' ', '').replace("name", "").replace("iso_3166_1", "").replace(":", "").replace("\'", "")
    return str1.split(",")[0::2]


def _count_lists(column: pd.Series) -> pd.DataFrame:
    counts: dict[str, int] = dict()
    for items in column:
        for elem in items:
            if elem not in counts:
                counts[elem] = 1
            else:
                counts[elem] += 1
    df = pd.DataFrame.from_dict(counts, orient='index')
    df.columns = ["number_of_movies"]
    return df.sort_values(by="number_of_movies", ascending=False)


def _names(pattern: str, element: Any) -> list[str]:
    result: list[str] = []
    if type(element) == type(str()):
        result = re.findall(pattern, element)
        prefix = pattern.split("\\w")[0]
        result = [x.replace(prefix, "") for x in result]
    return result


def _revenue_by_name(train_df: pd.DataFrame, column: str, pattern: str) -> pd.DataFrame:
    """Cells 72, 76, 92, 96: the training revenue summed by name over the non-missing rows."""
    sums: dict[str, Any] = {}
    size = len(train_df) - train_df[column].isna().sum()
    for element in train_df[["revenue", column]].values:
        if type(element[1]) == type(str()):
            for key in _names(pattern, element[1]):
                if key not in sums:
                    sums[key] = element[0]
                else:
                    sums[key] += element[0]
    for key in sums:
        sums[key] = sums[key] / size
    return pd.DataFrame.from_dict(sums, orient='index', columns=["mean_movies_revenue"])


def _flags(df: pd.DataFrame, source: str, prefix: str, values: Any, test: Any) -> pd.DataFrame:
    new = {prefix + v: df[source].apply(lambda x, v=v: test(v, x)) for v in values}
    return pd.concat([df, pd.DataFrame(new, index=df.index)], axis=1)


def author_features(train_df: pd.DataFrame, test_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Cells 20–172 on the two frames of the notebook; returns X and the test rows of X's columns."""
    train_df, test_df = train_df.copy(), test_df.copy()
    train_df["log_revenue"] = np.log1p(train_df.revenue)
    for column in ("title", "overview", "tagline"):
        for df in (train_df, test_df):
            df[column] = df[column].fillna("")
            df[column + "_len"] = df[column].apply(len)
            df["log_" + column + "_len"] = np.log1p(df[column + "_len"])
    for df in (train_df, test_df):
        df["log_budget"] = np.log1p(df.budget)

    for df in (train_df, test_df):
        df["genres_processed"] = df.genres.apply(_genres)
    genres_df = _count_lists(train_df["genres_processed"])
    for df in (train_df, test_df):
        df['num_genres'] = df['genres_processed'].apply(lambda x: len(x) if x != {} else 0)
    train_df = _flags(train_df, 'genres_processed', 'isGenre_', genres_df.index.values, lambda g, x: 1 if g in x else 0)
    test_df = _flags(test_df, 'genres_processed', 'isGenre_', genres_df.index.values, lambda g, x: 1 if g in x else 0)

    for df in (train_df, test_df):
        df["is_english_language"] = df.original_language.apply(lambda x: 1 if x == "en" else 0)

    # cell 46: the training frame gets the TEST frame's companies, aligned by index (author's line)
    train_df["production_companies"] = train_df.production_companies.fillna('NoProductionCompany')
    train_df["production_companies"] = test_df.production_companies.fillna('NoProductionCompany')
    for df in (train_df, test_df):
        df["production_companies_processed"] = df.production_companies.apply(_companies)
    production_companies_df = _count_lists(train_df["production_companies_processed"])
    for df in (train_df, test_df):
        df["num_of_production_companies"] = df.production_companies_processed.apply(len)
    train_df = _flags(train_df, 'production_companies_processed', 'isProductionCompany_',
                      production_companies_df.index.values, lambda g, x: 1 if g in x else 0)
    test_df = _flags(test_df, 'production_companies_processed', 'isProductionCompany_',
                     production_companies_df.index.values, lambda g, x: 1 if g in x else 0)

    for df in (train_df, test_df):
        df["production_countries_processed"] = df.production_countries.fillna("NaN").apply(_countries)
    production_countries_df = _count_lists(train_df["production_countries_processed"])
    train_df = _flags(train_df, 'production_countries_processed', 'isProductionCountry_',
                      production_countries_df.index.values, lambda c, x: 1 if c in x else 0)
    test_df = _flags(test_df, 'production_countries_processed', 'isProductionCountry_',
                     production_countries_df.index.values, lambda c, x: 1 if c in x else 0)

    for df in (train_df, test_df):
        df["log_popularity"] = np.log1p(df.popularity)
        df["runtime"] = df["runtime"].fillna(df["runtime"].mode()[0])
        df["runtime_in_hours"] = df.runtime / 360
        df["log_runtime"] = np.log1p(df.runtime)

    for df in (train_df, test_df):
        df["release_date"] = df["release_date"].fillna(df["release_date"].mode()[0])
        temp = df.release_date.apply(lambda x: datetime.strptime(x, '%m/%d/%y'))
        df["month"] = temp.apply(lambda x: x.month)
        df["season"] = df["month"] % 4
        df["year"] = temp.apply(lambda x: x.year)
        df["day_of_week"] = temp.apply(lambda x: x.weekday() + 1)
        df["week_of_year"] = temp.apply(lambda x: x.isocalendar()[1])

    def has(pattern: str) -> Any:
        return lambda top, element: 1 if top in _names(pattern, element) else 0

    actors_df = _revenue_by_name(train_df, "cast", NAME_PATTERN)
    top = actors_df.sort_values(by="mean_movies_revenue", ascending=False).head(10).index.values
    train_df = _flags(train_df, "cast", "has_top_actor_", top, has(NAME_PATTERN))
    test_df = _flags(test_df, "cast", "has_top_actor_", top, has(NAME_PATTERN))
    keywords_df = _revenue_by_name(train_df, "Keywords", NAME_PATTERN)
    top = keywords_df.sort_values(by="mean_movies_revenue", ascending=False).head(10).index.values
    train_df = _flags(train_df, "Keywords", "has_top_keyword_", top, has(NAME_PATTERN))
    test_df = _flags(test_df, "Keywords", "has_top_keyword_", top, has(NAME_PATTERN))

    for name, column, pattern in COUNTS:
        for df in (train_df, test_df):
            df[name] = df[column].str.count(pattern)
        train_df[name] = train_df[name].fillna(0)
        test_df[name] = test_df[name].fillna(0)
        if name == "num_of_male_crew":
            # cell 88: the test frame's male crew count is overwritten by its total crew count (author's line)
            test_df[name] = test_df.num_of_crew.fillna(0)
        for df in (train_df, test_df):
            df["log_" + name] = np.log1p(df[name])

    directors_df = _revenue_by_name(train_df, "crew", DIRECTOR_PATTERN)
    top = directors_df.sort_values(by="mean_movies_revenue", ascending=False).head(10).index.values
    train_df = _flags(train_df, "crew", "has_top_director_", top, has(DIRECTOR_PATTERN))
    test_df = _flags(test_df, "crew", "has_top_director_", top, has(DIRECTOR_PATTERN))
    producers_df = _revenue_by_name(train_df, "crew", PRODUCER_PATTERN)
    top = producers_df.sort_values(by="mean_movies_revenue", ascending=False).head(10).index.values
    # cell 98: producers are looked up with the directors' pattern (author's line)
    train_df = _flags(train_df, "crew", "has_top_producer_", top, has(DIRECTOR_PATTERN))
    test_df = _flags(test_df, "crew", "has_top_producer_", top, has(DIRECTOR_PATTERN))

    for name, pattern in CREW_COUNTS:
        for df in (train_df, test_df):
            df[name] = df["crew"].str.count(pattern)
            df[name] = df[name].fillna(0)
            df["log_" + name] = np.log1p(df[name])
    for df in (train_df, test_df):
        df["num_of_production_countries"] = df.production_countries_processed.apply(len)
        df["num_of_genres"] = df.genres_processed.apply(len)
        df['has_collection'] = [0 if pd.isnull(x) else 1 for x in df['belongs_to_collection']]
        df['has_homepage'] = [0 if pd.isnull(x) else 1 for x in df['homepage']]
        df['has_tag'] = [0 if len(x) == 0 else 1 for x in df['tagline']]

    for g in genres_df.index.values:
        genres_df.loc[g, "median_salary"] = train_df[train_df['isGenre_' + g] == 1].revenue.median()
    for p in genres_df.sort_values(by=["number_of_movies", "median_salary"], ascending=False).head(10).index.values:
        for df in (train_df, test_df):
            df['isTopGenre_' + p] = df['genres_processed'].apply(lambda x: 1 if p in x else 0)
            df['isTopGenre_Other'] = df['genres_processed'].apply(lambda x: 1 if p not in x else 0)
    for c in production_countries_df.index.values:
        production_countries_df.loc[c, "median_salary"] = train_df[train_df['isProductionCountry_' + c] == 1].revenue.median()
    for p in production_countries_df.sort_values(by=["number_of_movies", "median_salary"], ascending=False).head(10).index.values:
        for df in (train_df, test_df):
            df['isTopProductionCountry_' + p] = df['production_countries_processed'].apply(lambda x: 1 if p in x else 0)
    for p in production_companies_df.index.values:
        production_companies_df.loc[p, "median_salary"] = train_df[train_df['isProductionCompany_' + p] == 1].revenue.median()
    for p in production_companies_df.sort_values(by=["number_of_movies", "median_salary"], ascending=False).head(10).index.values:
        for df in (train_df, test_df):
            df['isTopProductionCompany_' + p] = df['production_companies_processed'].apply(lambda x: 1 if p in x else 0)

    columns = list(BASE_COLUMNS)
    for prefix in PREFIXES:
        columns.extend(c for c in train_df.columns if c.startswith(prefix))
    return train_df[columns], test_df[columns]


class AuthorFeatures(BaseEstimator, TransformerMixin):
    """Cells 20–172 over every row given: the first `first_part` rows are the notebook's train."""

    def __init__(self, first_part: int = 0) -> None:
        self.first_part = first_part

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorFeatures":
        self.revenue_ = np.asarray(y)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        cut = self.first_part
        train_df = X.iloc[:cut].reset_index(drop=True).assign(revenue=self.revenue_)
        test_df = X.iloc[cut:].reset_index(drop=True)
        X_train, X_test = author_features(train_df, test_df)
        return pd.concat([X_train, X_test], ignore_index=True)


def _xgb_search_space() -> dict[str, Any]:
    return {
        'learning_rate': (0.01, 1.0, 'log-uniform'),
        'min_child_weight': (0, 10),
        'n_estimators': (50, 300),
        'max_depth': (2, 12),
        'gamma': (1e-3, 1, 'log-uniform'),
        'subsample': (0.01, 1.0, 'uniform'),
        'colsample_bytree': (0.01, 1.0, 'uniform'),
        'colsample_bylevel': (0.01, 1.0, 'uniform'),
        'reg_lambda': (1e-1, 10, 'log-uniform'),
        'reg_alpha': (1e-2, 1.0, 'log-uniform'),
    }


def _lgb_search_space() -> dict[str, Any]:
    return {
        'num_leaves': (10, 100),
        'min_data_in_leaf': (10, 100),
        'n_estimators': (50, 100),
        'max_depth': (3, 12),
        'learning_rate': (0.01, 0.2, 'log-uniform'),
        "feature_fraction": (0.1, 1, 'uniform'),
        "bagging_fraction": (0.1, 1, 'uniform'),
        'lambda_l1': (0.1, 1, 'log-uniform'),
        'lambda_l2': (0.1, 1, 'log-uniform'),
    }


class TunedBlend(RegressorMixin, BaseEstimator):
    """Cells 178–227: Blend 19, the mean of the tuned XGBoost and LightGBM on selected features."""

    def __init__(self, kfold_splits: int = 5, n_iter: int = 12, early_stopping_rounds: int = 1000,
                 split_seed: int = 42, folds_seed: int = 42, bagging_seed: int = 11,
                 random_state: int = 0) -> None:
        self.kfold_splits = kfold_splits
        self.n_iter = n_iter
        self.early_stopping_rounds = early_stopping_rounds
        self.split_seed = split_seed
        self.folds_seed = folds_seed
        self.bagging_seed = bagging_seed
        self.random_state = random_state

    def _seed(self) -> int:
        return AUTHOR_SEED + self.random_state

    def _lgb_seed(self, params: dict[str, Any] | None = None) -> dict[str, Any]:
        # LightGBM's default seeds shifted by the run's seed: seed 0 is the author's run
        return {k: v + self.random_state for k, v in LGB_DEFAULT_SEEDS.items() if k not in (params or {})}

    def _xgb(self, **params: Any) -> xgb.XGBRegressor:
        return xgb.XGBRegressor(n_estimators=10000, seed=self._seed(), nthread=N_JOBS,
                                early_stopping_rounds=self.early_stopping_rounds, eval_metric='rmse', **params)

    def _lgb(self, params: dict[str, Any]) -> lgb.LGBMRegressor:
        return lgb.LGBMRegressor(**params, n_estimators=20000, nthread=N_JOBS, n_jobs=-1, **self._lgb_seed(params))

    def _lgb_fit(self, model: lgb.LGBMRegressor, x: pd.DataFrame, y: pd.Series, xv: pd.DataFrame, yv: pd.Series) -> None:
        model.fit(x, y, eval_set=[(x, y), (xv, yv)], eval_metric='rmse',
                  callbacks=[lgb.early_stopping(self.early_stopping_rounds, verbose=False)])

    def _folds(self, xtrain: pd.DataFrame, ytrain: pd.Series) -> list[tuple[Any, ...]]:
        folds = KFold(n_splits=self.kfold_splits, shuffle=False)
        return [(xtrain.iloc[t, :], xtrain.iloc[v, :], ytrain.iloc[t], ytrain.iloc[v])
                for t, v in folds.split(xtrain, ytrain)]

    def _search(self, estimator: Any, space: dict[str, Any], n_jobs: int, x: pd.DataFrame, y: pd.Series) -> Any:
        tuner = BayesSearchCV(
            estimator=estimator, search_spaces=space,
            cv=KFold(n_splits=self.kfold_splits, shuffle=True, random_state=self.folds_seed),
            scoring='neg_mean_squared_error', n_jobs=n_jobs, n_iter=self.n_iter, verbose=0,
            refit=True, random_state=self._seed())
        return tuner.fit(x, y)

    def fit(self, X: pd.DataFrame, y: Any) -> "TunedBlend":
        y = pd.Series(np.log1p(np.asarray(y, dtype=float)), index=X.index, name="log_revenue")
        xtrain, _, ytrain, _ = train_test_split(X, y, random_state=self.split_seed, test_size=0.3)
        folds = self._folds(xtrain, ytrain)

        # cells 180, 209: the last fold's baseline XGBoost picks the features
        xs, xv, ys, yv = folds[-1]
        base_xgb = self._xgb()
        base_xgb.fit(xs, ys, eval_set=[(xs, ys), (xv, yv)], verbose=False)
        sel = SelectFromModel(base_xgb, max_features=200, threshold=0.005, prefit=True)
        self.features_xgb_ = X.columns[sel.get_support()]

        # cells 201, 218: the last fold's baseline LightGBM picks the features
        base_lgb = self._lgb({"metric": 'rmse', "verbosity": -1})
        self._lgb_fit(base_lgb, xs, ys, xv, yv)
        sel = SelectFromModel(base_lgb, max_features=200, threshold=0.005, prefit=True)
        self.features_lgb_ = X.columns[sel.get_support()]

        # cell 203: LightGBM search on all features (result_lgbm)
        result_lgbm = self._search(
            lgb.LGBMRegressor(boosting_type='gbdt', n_jobs=2, nthread=N_JOBS, verbose=-1, **self._lgb_seed()),
            _lgb_search_space(), 1, xtrain, ytrain)
        # cells 182, 214: XGBoost search on its selected features
        x_sel = xtrain[self.features_xgb_]
        result = self._search(
            xgb.XGBRegressor(nthread=max(1, N_JOBS // 2), objective='reg:linear', verbosity=1,
                             random_state=self._seed()),
            _xgb_search_space(), 2, x_sel, ytrain)

        # cell 216
        best = result.best_params_
        self.xgb_models_ = []
        for xs, xv, ys, yv in self._folds(x_sel, ytrain):
            model = self._xgb(colsample_bytree=best["colsample_bytree"], gamma=best["gamma"],
                              learning_rate=best["learning_rate"], max_depth=best["max_depth"],
                              min_child_weight=best["min_child_weight"], reg_alpha=best["reg_alpha"],
                              reg_lambda=best["reg_lambda"], subsample=best["subsample"])
            model.fit(xs, ys, eval_set=[(xs, ys), (xv, yv)], verbose=False)
            self.xgb_models_.append(model)

        # cell 225
        best = result_lgbm.best_params_
        params = {
            'num_leaves': best["num_leaves"], 'min_data_in_leaf': best["min_data_in_leaf"],
            'max_depth': best["max_depth"], 'learning_rate': best["learning_rate"], "boosting": "gbdt",
            "feature_fraction": best["feature_fraction"], "bagging_freq": 1,
            "bagging_fraction": best["bagging_fraction"], "bagging_seed": self.bagging_seed,
            "metric": 'rmse', "lambda_l1": best["lambda_l1"], "lambda_l2": best["lambda_l2"], "verbosity": -1,
        }
        self.lgb_models_ = []
        for xs, xv, ys, yv in self._folds(xtrain[self.features_lgb_], ytrain):
            model = self._lgb(params)
            self._lgb_fit(model, xs, ys, xv, yv)
            self.lgb_models_.append(model)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        n = self.kfold_splits
        pred_xgb = np.zeros(len(X))
        for model in self.xgb_models_:
            pred_xgb += model.predict(X[self.features_xgb_]) / n
        pred_lgb = np.zeros(len(X))
        for model in self.lgb_models_:
            pred_lgb += model.predict(X[self.features_lgb_]) / n
        return (0.5 * np.expm1(pred_xgb)) + (0.5 * np.expm1(pred_lgb))


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    return Pipeline([("features", AuthorFeatures()), ("model", TunedBlend())])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    train, held = frame.loc[~test], frame.loc[test]
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    if "features" in pipeline.named_steps:
        pipeline.set_params(features__first_part=len(train))
    prepare, model = pipeline[:-1], pipeline.steps[-1][1]
    features = prepare.fit_transform(pd.concat([train, held]).drop(columns=[TARGET]), train[TARGET].to_numpy())
    fit_rows, held_rows = features.iloc[:len(train)], features.iloc[len(train):]
    model.fit(fit_rows, train[TARGET].to_numpy())
    predicted = model.predict(held_rows)
    metric = np.sqrt(mean_squared_log_error(held[TARGET].to_numpy(), np.clip(predicted, 0, None)))
    return RunResult(float(metric), held.index.to_numpy(), predicted)
