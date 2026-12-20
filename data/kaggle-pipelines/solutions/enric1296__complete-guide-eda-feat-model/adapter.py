"""CES adapter: Kaggle kernel enric1296/complete-guide-eda-feat-model (E70, 01.11.2026).

tmdb-box-office-prediction: the box-office revenue of a film. The notebook writes four
submissions (cells 136, 139, 141, 144) and names none as chosen; by 21.10/1 the last one
is carried over, the ensemble 0.3 · XGB FULL + 0.7 · CatBoost (cell 144). It is
re-expressed here as a scikit-learn Pipeline; the notebook is not executed. Cell numbers
are those of complete-guide-eda-feat-model.ipynb.

  target   — in `run`, on the training part only, as the author edits train: revenue of
             five films set by hand by id (cell 19), then revenue × 10⁶ for films with
             budget > 1000 and revenue < 100 (cell 24, budget after the cell 19 fixes),
             then log1p (cell 117; inside the model, which predicts expm1).
  features — the author's feature code, kept as written, on the training part ("train")
             and the holdout ("test") apart where the author does them apart and together
             where the author joins them (`first_part` rows are the training part):
             budget and runtime set by hand by id (cells 19, 21, 22: the train list on the
             training part, the test list on the holdout, where its ids > 3000 match
             nothing); log1p of budget and popularity (cell 29); imdb_id and poster_path
             dropped (cell 34); cast and crew parsed, top-6 cast names and director,
             producer, executive producer lists (cells 36–40; they reach no model column,
             but a value that is not a Python literal raises there, as in the notebook);
             spoken languages, their count and whether English is one (cells 51–53);
             original_language coded by the languages with more than 20 films over train
             and test together, the rest 'other' = 0 (cells 56–57); genres as 0/1 columns
             of every genre seen in train and test, in first-seen order, the last column of
             the joined frame dropped (cells 59, 64, 66, 69); Keywords count (cells 71–72);
             production companies: count, and three components of TruncatedSVD + l2
             Normalizer fitted on train over 0/1 columns of companies with more than 30
             films over train and test plus 'other' — only train's lists have small
             companies renamed 'other', test's do not (cells 74–77, the author's, kept);
             production countries the same with three components (cells 80–82); release
             date: the test gap set to 05/01/00, year, month, day, weekday, quarter, years
             past 2018 less 100 (cells 85, 86, 95); month and weekday dummies with the
             first level dropped, each part apart (cells 88, 90); five ratios (cells
             105–106); has_homepage, has_collection, has_tagline, title_different,
             isReleased (cell 108). The model sees the columns of cells 110–111 in that
             order.
  model    — 0.3 · expm1 of XGBRegressor(objective reg:linear, eta 0.01, max_depth 6,
             min_child_weight 3, subsample 0.8, colsample_bytree 0.8, colsample_bylevel
             0.5, gamma 1.45, 2000 trees; cells 123–124, 139) fitted on every training row,
             plus 0.7 · expm1 of CatBoostRegressor(10000 iterations, lr 0.01, depth 5,
             colsample_bylevel 0.7, bagging_temperature 0.2, RMSE, early stopping 200 with
             use_best_model; cells 126–127, 141) fitted on every training row and stopped
             on the train part of the author's train_test_split(test_size 0.2,
             random_state 12, cell 117) — rows it is fitted on, kept as written.

Seeds: the author's seed 12 is xgboost's seed, CatBoost's random_seed and the split of the
early-stopping rows; the run's model seed replaces the first two (the split stays 12, as a
validation split does in the other adapters). The author leaves both TruncatedSVD
(randomized) unseeded; here they take the run's model seed.

Behaviour on today's libraries (20.10/7), the same as the E71 check gives the original:
strings are object columns, as pandas read them in 2019 (pandas 3 would refuse the parsed
lists in a string column); the year is int64, as dt.year was before pandas 2 (pandas 3
gives int32 and refuses the int64 years of cell 95's apply); the runtime fixes of cell 22
are chained assignments (train.runtime[train.id == k] = v), which pandas 3 (copy-on-write)
silently drops — they are applied, as the author's pandas did. CatBoost writes no files (allow_writing_files
False; no effect on the model). One holdout film (id 2866) has runtime 0, which only the
train list of cell 22 would fix, so its budget_runtime_ratio is inf, as in the original;
both boosters take it at prediction.

Not carried over: plots, printouts and describe (cells 7–14, 26–27, 30–31, 41, 44–47, 54,
56, 61–62, 67–68, 78, 83, 92, 96, 98–102, 112–115, 128–133, 137, 142, 145, 147); the
genres SVD of cell 66 (its output f_train is overwritten unused); the early-stopped
xgb.train model of cells 119–122 and its submission (cell 136), which the ensemble does
not use; the submission files.

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric the
competition's RMSLE of revenue, negative predictions clipped at 0 for the logarithm; the
notebook prints only the RMSE of its xgb.train validation and CatBoost's log. Predictions
are revenue.

Data: the competition's training frame as check-data built it (E65), cached as
<data_dir>/frame.parquet on first load.
"""

import ast
import itertools
import os
from collections import Counter
from pathlib import Path
from typing import Any

import catboost as catb
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics import mean_squared_log_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import Normalizer

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "enric1296/complete-guide-eda-feat-model"
COMPETITION = "tmdb-box-office-prediction"
TASK = "regression"
TARGET = "revenue"
METRIC = "rmsle"
MSS_COLUMNS = ("production_companies", "cast", "budget")  # 20.10/4
# The boosters are built in fit, out of mpfi's reach; their depths are the blend's own.
MODEL_PARAMS = ("max_depth", "depth")
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))

# Cell 19, in order (1542 is set twice; the second wins).
TRAIN_FIXES = [
    (16, 'revenue', 192864), (90, 'budget', 30000000), (118, 'budget', 60000000),
    (149, 'budget', 18000000), (313, 'revenue', 12000000), (451, 'revenue', 12000000),
    (464, 'budget', 20000000), (470, 'budget', 13000000), (513, 'budget', 930000),
    (797, 'budget', 8000000), (819, 'budget', 90000000), (850, 'budget', 90000000),
    (1112, 'budget', 7500000), (1131, 'budget', 4300000), (1359, 'budget', 10000000),
    (1542, 'budget', 1), (1542, 'budget', 15800000), (1571, 'budget', 4000000),
    (1714, 'budget', 46000000), (1721, 'budget', 17500000), (1865, 'revenue', 25000000),
    (2268, 'budget', 17500000), (2491, 'revenue', 6800000), (2602, 'budget', 31000000),
    (2612, 'budget', 15000000), (2696, 'budget', 10000000), (2801, 'budget', 10000000),
]
# Cell 21.
TEST_FIXES = [
    (3889, 'budget', 15000000), (6733, 'budget', 5000000), (3197, 'budget', 8000000),
    (6683, 'budget', 50000000), (5704, 'budget', 4300000), (6109, 'budget', 281756),
    (7242, 'budget', 10000000), (7021, 'budget', 17540562), (5591, 'budget', 4000000),
    (4282, 'budget', 20000000),
]
# Cell 22.
TRAIN_RUNTIME = [(391, 86), (592, 90), (925, 95), (978, 93), (1256, 92), (1542, 93), (1875, 86),
                 (2151, 108), (2499, 108), (2646, 98), (2786, 111), (2866, 96)]
TEST_RUNTIME = [(4074, 103), (4222, 93), (4431, 100), (5520, 86), (5845, 83), (5849, 140),
                (6210, 104), (6804, 145), (7321, 87)]

FEATURES = ['budget', 'popularity', 'runtime', 'nb_spoken_languages', 'nb_production_companies',
            'english_spoken', 'language',
            'has_homepage', 'has_collection', 'isReleased', 'has_tagline', 'title_different',
            'Day', 'quarter', 'Year', 'nb_keywords',
            'Month2', 'Month3', 'Month4', 'Month5', 'Month6', 'Month7',
            'Ratiobudgetbypopularity', 'RatiopopularitybyYear',
            'RatoioruntimebyYear', 'budget_runtime_ratio', 'budget_Year_ratio',
            'Month8', 'Month9', 'Month10', 'Month11', 'Month12']
N_COMP = 3


def _fix(df: pd.DataFrame, fixes: list[tuple[int, str, int]], runtime: list[tuple[int, int]]) -> pd.DataFrame:
    df = df.copy()
    for k, column, value in fixes:
        if column in df.columns:
            df.loc[df['id'] == k, column] = value
    for k, value in runtime:
        df.loc[df.id == k, 'runtime'] = value
    return df


def _names(x: Any, i: int) -> list[Any]:
    return list(map(lambda d: list(d.values())[i], ast.literal_eval(x))) if isinstance(x, str) else []


def get_DirProdExP(df: pd.DataFrame) -> pd.DataFrame:
    df["Director"] = [[] for i in range(df.shape[0])]
    df["Producer"] = [[] for i in range(df.shape[0])]
    df["Executive Producer"] = [[] for i in range(df.shape[0])]
    df["Director"] = df.loc[df["crew"].notnull(), "crew"].apply(lambda x: [y["name"] for y in x if y["job"] == "Director"])
    df["Producer"] = df.loc[df["crew"].notnull(), "crew"].apply(lambda x: [y["name"] for y in x if y["job"] == "Producer"])
    df["Executive Producer"] = df.loc[df["crew"].notnull(), "crew"].apply(lambda x: [y["name"] for y in x if y["job"] == "Executive Producer"])
    return df


def lazzy_feat(df: pd.DataFrame) -> pd.DataFrame:
    df['Ratiobudgetbypopularity'] = df['budget'] / df['popularity']
    df['RatiopopularitybyYear'] = df['popularity'] / df['Year']
    df['RatoioruntimebyYear'] = df['runtime'] / df['Year']
    df['budget_runtime_ratio'] = df['budget'] / df['runtime']
    df['budget_Year_ratio'] = df['budget'] / df['Year']
    return df


def _reduced(train: pd.DataFrame, test: pd.DataFrame, column: str, big: list[str], seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Cells 77 and 82: 0/1 columns of the big values and 'other', TruncatedSVD + Normalizer fitted on train."""
    temp_train = train[['id', column]].copy()
    temp_test = test[['id', column]].copy()
    for p in big + ['other']:
        temp_train[p] = temp_train[column].apply(lambda x: 1 if p in x else 0)
        temp_test[p] = temp_test[column].apply(lambda x: 1 if p in x else 0)
    X_train = temp_train.drop([column, 'id'], axis=1).values
    X_test = temp_test.drop([column, 'id'], axis=1).values
    svd = make_pipeline(TruncatedSVD(n_components=N_COMP, random_state=seed), Normalizer(norm='l2', copy=False))
    return svd.fit_transform(X_train), svd.transform(X_test)


def author_features(train: pd.DataFrame, test: pd.DataFrame, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    train = _fix(train, TRAIN_FIXES, TRAIN_RUNTIME)
    test = _fix(test, TEST_FIXES, TEST_RUNTIME)
    for df in (train, test):
        df['budget'] = np.log1p(df['budget'])
        df['popularity'] = np.log1p(df['popularity'])
    train = train.drop(['imdb_id', 'poster_path'], axis=1)
    test = test.drop(['imdb_id', 'poster_path'], axis=1)
    for df in (train, test):
        for c in ("cast", "crew"):
            df.loc[df[c].notnull(), c] = df.loc[df[c].notnull(), c].apply(lambda x: ast.literal_eval(x))
        df.loc[df["cast"].notnull(), "cast"] = df.loc[df["cast"].notnull(), "cast"].apply(lambda x: [y["name"] for y in x if y["order"] < 6])
    train = get_DirProdExP(train)
    test = get_DirProdExP(test)

    for df in (train, test):
        df['spoken_languages'] = df['spoken_languages'].apply(lambda x: _names(x, 0))
        df['nb_spoken_languages'] = df.spoken_languages.apply(len)
        df['english_spoken'] = df.spoken_languages.apply(lambda x: 'en' in x)
    all_languages = pd.concat([train.original_language, test.original_language], axis=0).value_counts()
    main_languages = list(all_languages[all_languages > 20].index)
    dict_language = dict(zip(main_languages, range(1, len(main_languages) + 1)))
    dict_language['other'] = 0
    for df in (train, test):
        df['original_language'] = df.original_language.apply(lambda x: x if x in main_languages else 'other')
        df['language'] = df.original_language.apply(lambda x: dict_language[x])

    train['genres'] = train.genres.apply(lambda x: _names(x, 1))
    test['genres'] = test.genres.apply(lambda x: _names(x, 1))
    genres = Counter(itertools.chain.from_iterable(pd.concat((train.genres, test.genres), axis=0).values))
    temp_train = train[['id', 'genres']].copy()
    temp_test = test[['id', 'genres']].copy()
    for g in genres:
        temp_train[g] = temp_train.genres.apply(lambda x: 1 if g in x else 0)
        temp_test[g] = temp_test.genres.apply(lambda x: 1 if g in x else 0)
    my_genres = [g for g in genres if g != 'TV Movie']
    train = pd.concat([train, temp_train.iloc[:, 1:]], axis=1)
    train = train.drop(train.columns[-1], axis=1)
    test = pd.concat([test, temp_test.iloc[:, 1:]], axis=1)
    test = test.drop(test.columns[-1], axis=1)

    for df in (train, test):
        df['Keywords'] = df.Keywords.apply(lambda x: _names(x, 1))
        df['nb_keywords'] = df.Keywords.apply(len)
        df['production_companies'] = df.production_companies.apply(lambda x: _names(x, 0))
    production_companies = Counter(itertools.chain.from_iterable(pd.concat((train.production_companies, test.production_companies), axis=0).values))
    for df in (train, test):
        df['nb_production_companies'] = df.production_companies.apply(len)
    big_companies = [p for p in production_companies if production_companies[p] > 30]
    train['production_companies'] = train.production_companies.apply(lambda l: list(map(lambda x: x if x in big_companies else 'other', l)))
    f_train, f_test = _reduced(train, test, 'production_companies', big_companies, seed)
    for i in range(N_COMP):
        train['production_companies_reduced_{}'.format(i)] = f_train[:, i]
        test['production_companies_reduced_{}'.format(i)] = f_test[:, i]

    for df in (train, test):
        df['production_countries'] = df.production_countries.apply(lambda x: _names(x, 0))
    production_countries = Counter(itertools.chain.from_iterable(pd.concat((train.production_countries, test.production_countries), axis=0).values))
    big_countries = [p for p in production_countries if production_countries[p] > 30]
    train['production_countries'] = train.production_countries.apply(lambda l: list(map(lambda x: x if x in big_countries else 'other', l)))
    f_train, f_test = _reduced(train, test, 'production_countries', big_countries, seed)
    for i in range(N_COMP):
        train['production_countries_reduced_{}'.format(i)] = f_train[:, i]
        test['production_countries_reduced_{}'.format(i)] = f_test[:, i]

    test.loc[test.release_date.isna(), 'release_date'] = '05/01/00'
    for df in (train, test):
        df['release_date'] = pd.to_datetime(df['release_date'], format='%m/%d/%y')
        df['Year'] = df.release_date.dt.year.astype('int64')
        df['Month'] = df.release_date.dt.month
        df['Day'] = df.release_date.dt.day
        df['dayofweek'] = df.release_date.dt.dayofweek
        df['quarter'] = df.release_date.dt.quarter
    dummies = pd.get_dummies(train['Month'], drop_first=True).rename(columns=lambda x: 'Month' + str(x))
    dummies2 = pd.get_dummies(test['Month'], drop_first=True).rename(columns=lambda x: 'Month' + str(int(x)))
    train = pd.concat([train, dummies], axis=1)
    test = pd.concat([test, dummies2], axis=1)
    ddow = pd.get_dummies(train['dayofweek'], drop_first=True).rename(columns=lambda x: 'dayofweek' + str(x))
    ddow2 = pd.get_dummies(test['dayofweek'], drop_first=True).rename(columns=lambda x: 'dayofweek' + str(int(x)))
    train = pd.concat([train, ddow], axis=1)
    test = pd.concat([test, ddow2], axis=1)
    for df in (train, test):
        df.loc[df['Year'] > 2018, 'Year'] = df.loc[df['Year'] > 2018, 'Year'].apply(lambda x: x - 100)
    train = lazzy_feat(train)
    test = lazzy_feat(test)
    for df in (train, test):
        df['has_homepage'] = np.where(df['homepage'].isna(), 0, 1)
        df['has_collection'] = np.where(df['belongs_to_collection'].isna(), 0, 1)
        df['has_tagline'] = np.where(df['tagline'].isna(), 0, 1)
        df['title_different'] = np.where(df['original_title'] == df['title'], 0, 1)
        df['isReleased'] = np.where(df['status'] != 'Released', 0, 1)

    features = list(FEATURES)
    features += [col for col in train.columns if 'dayofweek' in col and col != "dayofweek"]
    features += my_genres
    features += ['production_companies_reduced_{}'.format(i) for i in range(N_COMP)]
    features += ['production_countries_reduced_{}'.format(i) for i in range(N_COMP)]
    return train[features], test[features]


class AuthorFeatures(BaseEstimator, TransformerMixin):
    """Cells 19–111 over every row: the first `first_part` rows are train, the rest test."""

    def __init__(self, first_part: int = 0, random_state: int = 0) -> None:
        self.first_part = first_part
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorFeatures":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.astype({c: object for c in X.columns if pd.api.types.is_string_dtype(X[c])})
        cut = self.first_part or len(X)
        train, test = author_features(X.iloc[:cut], X.iloc[cut:], self.random_state)
        return pd.concat([train, test])


class XgbCatBlend(RegressorMixin, BaseEstimator):
    """Cells 117–144: 0.3 · XGB FULL + 0.7 · CatBoost, both on log1p(revenue)."""

    def __init__(self, max_depth: int = 6, n_estimators: int = 2000, depth: int = 5,
                 iterations: int = 10000, valid_seed: int = 12, random_state: int = 12) -> None:
        self.max_depth = max_depth
        self.n_estimators = n_estimators
        self.depth = depth
        self.iterations = iterations
        self.valid_seed = valid_seed
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y: Any) -> "XgbCatBlend":
        y = pd.Series(np.asarray(y), index=X.index).apply(np.log1p)
        X_train, _, y_train, _ = train_test_split(X, y, test_size=0.2, random_state=self.valid_seed, shuffle=True)
        self.xgb_ = xgb.XGBRegressor(objective='reg:linear', eta=0.01, max_depth=self.max_depth,
                                     min_child_weight=3, subsample=0.8, colsample_bytree=0.8,
                                     colsample_bylevel=0.50, gamma=1.45, eval_metric='rmse',
                                     seed=self.random_state, n_estimators=self.n_estimators,
                                     n_jobs=N_JOBS)
        self.xgb_.fit(X.values, y)
        self.cat_ = catb.CatBoostRegressor(iterations=self.iterations, learning_rate=0.01,
                                           depth=self.depth, eval_metric='RMSE',
                                           colsample_bylevel=0.7, bagging_temperature=0.2,
                                           metric_period=None, early_stopping_rounds=200,
                                           random_seed=self.random_state, thread_count=N_JOBS,
                                           allow_writing_files=False)
        self.cat_.fit(X, y, eval_set=(X_train, y_train), verbose=False, use_best_model=True)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        xgb_pred_f = np.expm1(self.xgb_.predict(X.values))
        catb_pred = np.expm1(self.cat_.predict(X.values))
        return 0.3 * xgb_pred_f + 0.7 * catb_pred


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    return Pipeline([("features", AuthorFeatures()), ("model", XgbCatBlend())])


def train_target(train: pd.DataFrame) -> np.ndarray:
    """Cells 19 and 24 on the training part's revenue."""
    train = _fix(train, TRAIN_FIXES, [])
    power_six = train.id[train.budget > 1000][train.revenue < 100]
    for k in power_six:
        train.loc[train['id'] == k, 'revenue'] = train.loc[train['id'] == k, 'revenue'] * 1000000
    return train[TARGET].to_numpy()


def rmsle(y: Any, predicted: Any) -> float:
    return float(np.sqrt(mean_squared_log_error(y, np.clip(predicted, 0, None))))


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
    model.fit(fit_rows, train_target(train))
    predicted = model.predict(held_rows)
    return RunResult(rmsle(held[TARGET], predicted), held.index.to_numpy(), predicted)
