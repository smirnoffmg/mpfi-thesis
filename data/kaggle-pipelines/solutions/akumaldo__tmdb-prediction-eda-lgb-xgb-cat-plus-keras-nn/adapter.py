"""CES adapter: Kaggle kernel akumaldo/tmdb-prediction-eda-lgb-xgb-cat-plus-keras-nn (E70, 03.11.2026).

tmdb-box-office-prediction: the box-office revenue of a film. The notebook's blend of
LightGBM, XGBoost and CatBoost re-expressed as a scikit-learn Pipeline; the notebook is not
executed. Cell numbers are those of tmdb-prediction-eda-lgb-xgb-cat-plus-keras-nn.ipynb.

  features — the author's feature code, kept as written (cells 8–143, 152): JSON columns
             parsed (cell 8); train and test joined with a `source` label (cell 13);
             collection name and flag (cell 18), first genre (cell 23), number of cast
             members and flags of the 15 most common actors and characters (cells 34, 38,
             43), number of crew members and flags of the 20 most common crew names
             (cells 50, 52), number of keywords and flags of the 30 most common (cells 62–
             67), number of spoken languages and flags of the 30 most common (cell 74),
             number of countries and flags of the 20 most common (cell 81), number of
             companies and flags of the 20 most common (cells 86–87), homepage flag
             (cell 94), English original language flag (cell 110), release month, day,
             year (two-digit years to 19xx/20xx), weekday and quarter (cell 119), title
             length (cell 133), dropped columns (cells 142–143); the "most common" counts
             are taken over train and test rows together, as the author's concatenation
             does, so the step is fitted on every row at once: the training part first,
             the holdout after (`first_part` rows). The parts are then one-hot encoded
             apart (collection name and genre) and cut to their common columns
             (pd.get_dummies + align join='inner', cell 152).
  model    — the mean of three boosters' predictions of log1p revenue (cells 101, 143,
             169), each the mean over 10 folds (KFold shuffle, random_state 42) of a model
             stopped early after 200 rounds on the fold's validation part (cell 149):
             LGBMRegressor (gbdt, 30 leaves, min_data_in_leaf 20, max_depth 6, lr 0.01,
             feature_fraction 0.9, bagging 0.9 every iteration, bagging_seed 11, lambda_l1
             0.2, up to 20000 trees; cell 155), xgb.train (eta 0.01, max_depth 7, subsample
             0.8, colsample_bytree 0.8, seed 11, up to 20000 rounds, prediction at the best
             iteration; cell 160), CatBoostRegressor (lr 0.002, depth 5, l2_leaf_reg 10,
             colsample_bylevel 0.8, bagging_temperature 0.2, overfitting detector Iter with
             od_wait 100, random_seed 11, up to 20000 iterations, best model; cell 165).
             Predictions are expm1 of the blend (cell 169).

Seeds: the author seeds the three boosters with 11 and the folds with 42. The run's model
seed replaces 11 in all three boosters (LightGBM's bagging_seed, XGBoost's seed,
CatBoost's random_seed); the author's model is model seed 11. The folds keep 42, the
author's fixed split. LightGBM's feature_fraction_seed stays at its default, as the author
leaves it.

Behaviour on today's libraries (20.10/7), the same as the E71 check gives the original:
one-hot columns as uint8 (pandas 2 made get_dummies bool, and a frame of bool and float
columns turns into an object matrix, which XGBoost refuses); XGBoost objective
reg:squarederror for the removed reg:linear and iteration_range for the removed
ntree_limit; LightGBM early stopping and logging as callbacks; string columns as object,
as pandas read them in 2019.

Not carried over: EDA, prints and plots (cells 9–11, 14, 19–31, 35–37, 39–41, 48, 56–60,
71–72, 76, 78, 82, 85, 89–92, 99–108, 111, 116, 120–129, 134–140, 144–145, 153, 157–158,
161–162, 166), the memory-saving function (cell 6, never called), the numeric pipeline of
cell 147 (used only for the neural network), feature importance (cell 149's lgb branch),
the single-model submissions (cells 159, 163, 167), and the Keras network (cells 171–176):
it is fitted but never predicts and writes no submission; the last submission is the blend
of cell 169 (21.10/1).

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric the
competition's RMSLE of revenue; the notebook prints per-fold RMSE of log revenue on its own
folds. Predictions are revenue.

Data: the competition's training frame as check-data built it (E65), cached as
<data_dir>/frame.parquet on first load.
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
from catboost import CatBoostRegressor
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin
from sklearn.metrics import mean_squared_log_error
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "akumaldo/tmdb-prediction-eda-lgb-xgb-cat-plus-keras-nn"
COMPETITION = "tmdb-box-office-prediction"
TASK = "regression"
TARGET = "revenue"
METRIC = "rmsle"
MSS_COLUMNS = ("production_companies", "cast", "budget")  # 20.10/4
# The boosters are built in fit, out of mpfi's reach; these are their own settings.
MODEL_PARAMS = ("num_leaves", "max_depth", "depth")
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))

DICT_COLUMNS = ['belongs_to_collection', 'genres', 'production_companies',
                'production_countries', 'spoken_languages', 'Keywords', 'cast', 'crew']
N_FOLD = 10
FOLD_SEED = 42
AUTHOR_SEED = 11


def text_to_dict(df: pd.DataFrame) -> pd.DataFrame:
    for column in DICT_COLUMNS:
        df[column] = df[column].apply(lambda x: {} if pd.isna(x) else ast.literal_eval(x))
    return df


def dict_one_hot_code(dataset: pd.DataFrame, name_column: str, name_new_column: str) -> None:
    list_of_values = list(dataset[name_column].apply(lambda x: [i['name'] for i in x] if x != {} else []).values)
    top_list_values = [m[0] for m in Counter([i for j in list_of_values for i in j]).most_common(20)]
    for g in top_list_values:
        dataset[name_new_column + "_" + g] = dataset[name_column].apply(lambda x: 1 if g in str(x) else 0)


def counting_number_of_values_dict(dataset: pd.DataFrame, name_column: str) -> pd.Series:
    return dataset[name_column].apply(lambda x: len(x) if x != {} else 0)


def author_frame(data: pd.DataFrame) -> pd.DataFrame:
    """Cells 18–142 over train and test rows together."""
    data['collection_name'] = data['belongs_to_collection'].apply(lambda x: x[0]['name'] if x != {} else "None")
    data['is_part_of_collection'] = data['belongs_to_collection'].apply(lambda x: len(x) if x != {} else 0)
    data.drop('belongs_to_collection', axis=1, inplace=True)
    data['genre'] = data['genres'].apply(lambda x: x[0]['name'] if x != {} else "None")
    data.drop('genres', axis=1, inplace=True)

    list_of_cast_names = list(data['cast'].apply(lambda x: [i['name'] for i in x] if x != {} else []).values)
    data['number_cast'] = counting_number_of_values_dict(data, 'cast')
    list_of_cast_characters = list(data['cast'].apply(lambda x: [i['character'] for i in x] if x != {} else []).values)
    top_cast_names = [m[0] for m in Counter([i for j in list_of_cast_names for i in j]).most_common(15)]
    for g in top_cast_names:
        data['cast_name_' + g] = data['cast'].apply(lambda x: 1 if g in str(x) else 0)
    top_cast_characters = [m[0] for m in Counter([i for j in list_of_cast_characters for i in j]).most_common(15)]
    for g in top_cast_characters:
        data['cast_character_' + g] = data['cast'].apply(lambda x: 1 if g in str(x) else 0)
    data.drop('cast', axis=1, inplace=True)

    data['crew_total'] = counting_number_of_values_dict(data, 'crew')
    dict_one_hot_code(data, name_column='crew', name_new_column='crew_name')
    data.drop('crew', axis=1, inplace=True)

    data['keywords_num'] = counting_number_of_values_dict(data, 'Keywords')
    list_of_keywords = list(data['Keywords'].apply(lambda x: [i['name'] for i in x] if x != {} else []).values)
    data['all_Keywords'] = data['Keywords'].apply(lambda x: ' '.join(sorted([i['name'] for i in x])) if x != {} else '')
    top_keywords = [m[0] for m in Counter([i for j in list_of_keywords for i in j]).most_common(30)]
    for g in top_keywords:
        data['keyword_' + g] = data['all_Keywords'].apply(lambda x: 1 if g in x else 0)
    data.drop(['Keywords', 'all_Keywords'], axis=1, inplace=True)

    languages = list(data['spoken_languages'].apply(lambda x: [i['name'] for i in x] if x != {} else []).values)
    data['num_languages'] = counting_number_of_values_dict(data, 'spoken_languages')
    data['all_languages'] = data['spoken_languages'].apply(lambda x: ' '.join(sorted([i['name'] for i in x])) if x != {} else '')
    top_languages = [m[0] for m in Counter([i for j in languages for i in j]).most_common(30)]
    for g in top_languages:
        data['language_' + g] = data['all_languages'].apply(lambda x: 1 if g in x else 0)
    data.drop(['spoken_languages', 'all_languages'], axis=1, inplace=True)

    data['num_countries'] = counting_number_of_values_dict(data, 'production_countries')
    dict_one_hot_code(data, name_column='production_countries', name_new_column='production_country')
    data.drop('production_countries', axis=1, inplace=True)
    data['prod_companies_total_number'] = counting_number_of_values_dict(data, 'production_companies')
    dict_one_hot_code(data, 'production_companies', 'all_production_companies')
    data.drop('production_companies', axis=1, inplace=True)

    data['has_homepage'] = 0
    data.loc[data['homepage'].isnull() == False, 'has_homepage'] = 1  # noqa: E712
    data.drop('homepage', axis=1, inplace=True)
    data['budget_log'] = np.log1p(data['budget'])
    data['is_english_original_language'] = 0
    data.loc[data['original_language'] == 'en', 'is_english_original_language'] = 1
    data.drop('original_language', axis=1, inplace=True)

    data[['release_month', 'release_day', 'release_year']] = data['release_date'].str.split('/', expand=True).replace(np.nan, -1).astype(int)
    data.loc[(data['release_year'] <= 19) & (data['release_year'] < 100), "release_year"] += 2000
    data.loc[(data['release_year'] > 19) & (data['release_year'] < 100), "release_year"] += 1900
    release_date = pd.to_datetime(data['release_date'])
    data['release_dayofweek'] = release_date.dt.dayofweek
    data['release_quarter'] = release_date.dt.quarter
    data['title_length'] = data['original_title'].apply(lambda x: len(x) if x != '' else 0)

    data.drop(['imdb_id', 'poster_path', 'release_date', 'status', 'budget_log', 'cast_character_', 'language_'], axis=1, inplace=True)
    return data.drop(['original_title', 'overview', 'tagline', 'title'], axis=1)


class AuthorFeatures(BaseEstimator, TransformerMixin):
    """Cells 8–152 over every row; the parts are one-hot encoded apart, as the author does."""

    def __init__(self, first_part: int = 0) -> None:
        self.first_part = first_part

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorFeatures":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.astype({c: object for c in X.columns if pd.api.types.is_string_dtype(X[c])})
        cut = self.first_part or len(X)
        train = text_to_dict(X.iloc[:cut].copy())
        test = text_to_dict(X.iloc[cut:].copy())
        train['source'] = 'train'
        test['source'] = 'test'
        data = author_frame(pd.concat([train, test], ignore_index=True))
        train = data[data['source'] == 'train'].drop(['id', 'source'], axis=1)
        if cut == len(X):
            return pd.get_dummies(train, dtype=np.uint8)
        test = data[data['source'] == 'test'].drop(['id'], axis=1)
        train_dummies = pd.get_dummies(train, dtype=np.uint8)
        test_dummies = pd.get_dummies(test, dtype=np.uint8)
        train_dummies, test_dummies = train_dummies.align(test_dummies, axis=1, join='inner')
        return pd.concat([train_dummies, test_dummies])


class AuthorBlend(RegressorMixin, BaseEstimator):
    """Cells 149–169: the mean of 10-fold LightGBM, XGBoost and CatBoost."""

    def __init__(self, num_leaves: int = 30, max_depth: int = 7, depth: int = 5,
                 random_state: int = AUTHOR_SEED) -> None:
        self.num_leaves = num_leaves
        self.max_depth = max_depth
        self.depth = depth
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y: Any) -> "AuthorBlend":
        y = np.asarray(y, dtype=float)
        lgb_params = {'num_leaves': self.num_leaves, 'min_data_in_leaf': 20, 'objective': 'regression',
                      'max_depth': 6, 'learning_rate': 0.01, "boosting": "gbdt", "feature_fraction": 0.9,
                      "bagging_freq": 1, "bagging_fraction": 0.9, "bagging_seed": self.random_state,
                      "metric": 'rmse', "lambda_l1": 0.2}
        xgb_params = {'eta': 0.01, 'objective': 'reg:squarederror', 'max_depth': self.max_depth,
                      'subsample': 0.8, 'colsample_bytree': 0.8, 'eval_metric': 'rmse',
                      'seed': self.random_state, 'nthread': N_JOBS}
        cat_params = {'learning_rate': 0.002, 'depth': self.depth, 'l2_leaf_reg': 10,
                      'colsample_bylevel': 0.8, 'bagging_temperature': 0.2, 'od_type': 'Iter',
                      'od_wait': 100, 'random_seed': self.random_state, 'allow_writing_files': False,
                      'thread_count': N_JOBS}
        folds = KFold(n_splits=N_FOLD, shuffle=True, random_state=FOLD_SEED)
        self.models_: dict[str, list[Any]] = {'lgb': [], 'xgb': [], 'cat': []}
        for train_index, valid_index in folds.split(X):
            X_train, X_valid = X.values[train_index], X.values[valid_index]
            y_train, y_valid = y[train_index], y[valid_index]
            model = lgb.LGBMRegressor(**lgb_params, n_estimators=20000, num_threads=N_JOBS, verbose=-1)
            model.fit(X_train, y_train, eval_set=[(X_train, y_train), (X_valid, y_valid)], eval_metric='rmse',
                      callbacks=[lgb.early_stopping(200, verbose=False)])
            self.models_['lgb'].append(model)
            train_data = xgb.DMatrix(data=X_train, label=y_train)
            valid_data = xgb.DMatrix(data=X_valid, label=y_valid)
            watchlist = [(train_data, 'train'), (valid_data, 'valid_data')]
            booster = xgb.train(dtrain=train_data, num_boost_round=20000, evals=watchlist,
                                early_stopping_rounds=200, verbose_eval=False, params=xgb_params)
            self.models_['xgb'].append(booster)
            cat = CatBoostRegressor(iterations=20000, eval_metric='RMSE', **cat_params)
            cat.fit(X_train, y_train, eval_set=(X_valid, y_valid), cat_features=[], use_best_model=True, verbose=False)
            self.models_['cat'].append(cat)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        prediction_lgb = np.zeros(X.shape[0])
        for model in self.models_['lgb']:
            prediction_lgb += model.predict(X, num_iteration=model.best_iteration_)
        prediction_lgb /= N_FOLD
        prediction_xgb = np.zeros(X.shape[0])
        for booster in self.models_['xgb']:
            prediction_xgb += booster.predict(xgb.DMatrix(X.values), iteration_range=(0, booster.best_iteration + 1))
        prediction_xgb /= N_FOLD
        prediction_cat = np.zeros(X.shape[0])
        for cat in self.models_['cat']:
            prediction_cat += cat.predict(X)
        prediction_cat /= N_FOLD
        return (prediction_lgb + prediction_xgb + prediction_cat) / 3


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    return Pipeline([("features", AuthorFeatures()), ("model", AuthorBlend())])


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
    model.fit(fit_rows, np.log1p(train[TARGET].to_numpy()))
    predicted = np.expm1(model.predict(held_rows))
    return RunResult(rmsle(held[TARGET], predicted), held.index.to_numpy(), predicted)
