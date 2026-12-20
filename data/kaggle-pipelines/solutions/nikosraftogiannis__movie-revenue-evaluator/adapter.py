"""CES adapter: Kaggle kernel nikosraftogiannis/movie-revenue-evaluator (E70, 01.11.2026).

tmdb-box-office-prediction: a film's worldwide box office revenue. The notebook's
model re-expressed as a scikit-learn Pipeline; the notebook is not executed. Cell
numbers are those of movie-revenue-evaluator.ipynb.

  features — the author's transformers, kept as written: the eight JSON-like columns
             parsed with literal_eval, NaN as {} (cell 23); homepage and
             belongs_to_collection as 0/1 (cell 24); the 30 most common names of genres,
             production countries, spoken languages and production companies as
             substring flags on the dict's text, the four columns dropped (cells 25, 32,
             35); release date as year, month and day (cell 28); cast length, flags for
             the 30 most common cast names and characters and counts by gender (cell 26);
             the same for crew names, jobs and departments (cell 27); the author's
             hand-fixed budgets by id (first half of cell 29). The most common values
             are counted on the training part (cell 35 counts them on train.csv and
             uses them for the test).
  model    — the author's model choice (cells 31, 40–59): ten columns dropped (cell 35),
             gaps filled with the training medians (cell 31), the target hand-fixed by
             id and multiplied by 10^6 where budget > 1000 and revenue < 100 (second
             half of cell 29, here applied to y); a 10 % validation split (cell 31);
             five RandomForestRegressor(n_estimators=100) on log1p(revenue), the one of
             lowest validation RMSE kept (cells 45, 50); the grid search of cell 52
             (27 forests × 10 folds) chosen instead when cell 54's RMSE is lower — cell
             54 takes the RMSE of the last of the five forests, not of the grid model,
             so the grid model wins only when the last forest is the best (equal
             RMSE, cell 57); the chosen model refitted on training + validation rows in
             that order (cell 59). On the holdout gaps are filled with the holdout's own
             medians (cell 62) and the prediction is expm1.

The author seeds nothing (decision of 01.11, (a)): the split takes random_state =
model seed, forest i of the five takes 5 · seed + i (distinct forests, none shared
between seeds 0, 1, 2), the grid's forest the model seed. The grid search runs only
when it is chosen: with every step seeded apart, nothing else draws from it, so the
result is the same as running it always.

Kept author's quirks: substring flags (a name inside a longer name counts), cell
54's RMSE of the wrong model, test-median imputation. The pandas Series of cell 28
is aligned by position: the frame is renumbered from 0 inside the features, as
read_csv would give it, and the labels restored after.

Not carried over: EDA and plots (cells 9–20), the linear regressions and decision
trees of cells 41 and 43 (compared in cell 46 and never chosen), feature importance
(cells 49–50, 55), the validation printout of cell 59, the submission file (cell 62).

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), RMSLE on
revenue — the RMSE on log1p of cells 41–59 and the competition's metric.

Data: the competition's training frame as check-data built it (E65), cached as
<data_dir>/frame.parquet on first load.
"""

from ast import literal_eval
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_squared_log_error
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "nikosraftogiannis/movie-revenue-evaluator"
COMPETITION = "tmdb-box-office-prediction"
TASK = "regression"
TARGET = "revenue"
METRIC = "rmsle"
MSS_COLUMNS = ("production_companies", "cast", "budget")  # 20.10/4
# The forests are built inside the model's fit, out of mpfi's sight.
MODEL_PARAMS = ("n_estimators",)
SPLIT_SEED = kaggle.SPLIT_SEED

TEXT_TO_DICT = ['belongs_to_collection', 'genres', 'production_companies',
                'production_countries', 'spoken_languages', 'Keywords', 'cast', 'crew']
BOOLEAN_FEATURES = ['homepage', 'belongs_to_collection']
ONE_HOT_OBJECTS = ['genres', 'production_countries', 'spoken_languages', 'production_companies']
DROP_FEATURES = ['id', 'original_language', 'Keywords', 'imdb_id', 'status', 'poster_path',
                 'original_title', 'overview', 'tagline', 'title']
BUDGET_FIXES = {90: 30000000, 118: 60000000, 149: 18000000, 464: 20000000, 470: 13000000,
                513: 930000, 797: 8000000, 819: 90000000, 850: 90000000, 1112: 7500000,
                1131: 4300000, 1359: 10000000, 1542: 1, 1570: 15800000, 1571: 4000000,
                1714: 46000000, 1721: 17500000, 2268: 17500000, 2602: 31000000,
                2612: 15000000, 2696: 10000000, 2801: 10000000, 3889: 15000000,
                6733: 5000000, 3197: 8000000, 6683: 50000000, 5704: 4300000, 6109: 281756,
                7242: 10000000, 7021: 17540562, 5591: 4000000, 4282: 20000000}
REVENUE_FIXES = {16: 192864, 313: 12000000, 451: 12000000, 1865: 25000000, 2491: 6800000}
# The author's order of the fixes in cell 29: revenue and budget lines interleave, but
# each touches its own column, so applying the budgets first and the revenues after
# (with the x10^6 rule last, as in the cell) is the same.
PARAM_GRID = [
    {'bootstrap': [False], 'n_estimators': [200, 250, 300], 'max_features': [60, 80, 100]},
    {'oob_score': [True, False], 'n_estimators': [150, 180, 200], 'max_features': [40, 50, 60]},
]


def _text_to_dict(X: pd.DataFrame) -> pd.DataFrame:
    for column in TEXT_TO_DICT:
        X[column] = X[column].apply(lambda x: {} if pd.isna(x) else literal_eval(x))
    return X


def _boolean(X: pd.DataFrame) -> pd.DataFrame:
    try:
        for column in BOOLEAN_FEATURES:
            X[column] = X[column].apply(lambda x: 1 if x != {} and pd.isna(x) == False else 0)  # noqa: E712
    except Exception as ex:
        print("Boolean transformer error:", ex)
    return X


def _one_hot(X: pd.DataFrame, top_values: list[list[str]]) -> pd.DataFrame:
    try:
        for i, feature in enumerate(ONE_HOT_OBJECTS):
            for name in top_values[i]:
                X[f'{feature}_{name}'] = X[feature].apply(lambda x: 1 if name in str(x) else 0)
        X = X.drop(ONE_HOT_OBJECTS, axis=1)
    except Exception as ex:
        print("One hot tansformer error:", ex)
    return X


def _date(X: pd.DataFrame) -> pd.DataFrame:
    try:
        X['year'] = pd.Series(pd.DatetimeIndex(X['release_date']).year)
        X['month'] = pd.Series(pd.DatetimeIndex(X['release_date']).month)
        X['day'] = pd.Series(pd.DatetimeIndex(X['release_date']).day)
        X = X.drop('release_date', axis=1)
    except Exception as ex:
        print("Date transformer pipeline error:", ex)
    return X


def _cast(X: pd.DataFrame, names: list[str], chars: list[str]) -> pd.DataFrame:
    try:
        X['cast_len'] = X['cast'].apply(lambda x: len(x) if x != {} else 0)
        for name in names:
            X[f'cast_name_{name}'] = X['cast'].apply(lambda x: 1 if name in str(x) else 0)
        for name in chars:
            X[f'cast_char_{name}'] = X['cast'].apply(lambda x: 1 if name in str(x) else 0)
        X['cast_gender_undef'] = X['cast'].apply(lambda x: sum([1 for i in x if i['gender'] == 0]))
        X['cast_gender_male'] = X['cast'].apply(lambda x: sum([1 for i in x if i['gender'] == 1]))
        X['cast_gender_female'] = X['cast'].apply(lambda x: sum([1 for i in x if i['gender'] == 2]))
        X = X.drop('cast', axis=1)
    except Exception as ex:
        print("Cast transformer error:", ex)
    return X


def _crew(X: pd.DataFrame, names: list[str], jobs: list[str], departments: list[str]) -> pd.DataFrame:
    try:
        X['crew_len'] = X['crew'].apply(lambda x: len(x) if x != {} else 0)
        for name in names:
            X[f'crew_name_{name}'] = X['crew'].apply(lambda x: 1 if name in str(x) else 0)
        for name in jobs:
            X[f'crew_job_{name}'] = X['crew'].apply(lambda x: 1 if name in str(x) else 0)
        for name in departments:
            X[f'crew_department_{name}'] = X['crew'].apply(lambda x: 1 if name in str(x) else 0)
        X['crew_gender_undef'] = X['crew'].apply(lambda x: sum([1 for i in x if i['gender'] == 0]))
        X['crew_gender_male'] = X['crew'].apply(lambda x: sum([1 for i in x if i['gender'] == 1]))
        X['crew_gender_female'] = X['crew'].apply(lambda x: sum([1 for i in x if i['gender'] == 2]))
        X = X.drop('crew', axis=1)
    except Exception as ex:
        print("Crew transformer error:", ex)
    return X


def _fix_budget(X: pd.DataFrame) -> pd.DataFrame:
    for movie, budget in BUDGET_FIXES.items():
        X.loc[X['id'] == movie, 'budget'] = budget
    return X


def _fix_revenue(X: pd.DataFrame, y: pd.Series) -> pd.Series:
    y = y.copy()
    for movie, revenue in REVENUE_FIXES.items():
        y[(X['id'] == movie).to_numpy()] = revenue
    power_six = ((X['budget'] > 1000) & (y < 100)).to_numpy()
    y[power_six] = y[power_six] * 1000000
    return y


def top_values(X: pd.DataFrame, column: str, attribute: str) -> list[str]:
    values = X[column].apply(lambda x: [i[attribute] for i in x] if x != {} else []).values
    return [i[0] for i in Counter([j for i in values for j in i]).most_common(30)]


class AuthorFeatures(BaseEstimator, TransformerMixin):
    """Cells 23–29 and 35: the author's feature pipeline with its top-30 lists."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorFeatures":
        data = _text_to_dict(X.reset_index(drop=True).copy())
        self.one_hot_top_ = [top_values(data, c, 'name') for c in ONE_HOT_OBJECTS]
        self.cast_top_ = (top_values(data, 'cast', 'name'), top_values(data, 'cast', 'character'))
        self.crew_top_ = (top_values(data, 'crew', 'name'), top_values(data, 'crew', 'job'),
                          top_values(data, 'crew', 'department'))
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        index = X.index
        X = _text_to_dict(X.reset_index(drop=True).copy())
        X = _one_hot(_boolean(X), self.one_hot_top_)
        X = _crew(_cast(_date(X), *self.cast_top_), *self.crew_top_)
        X = _fix_budget(X)
        X.index = index
        return X


def _rmse(model: Any, X: pd.DataFrame, y: pd.Series) -> float:
    return float(np.sqrt(mean_squared_error(np.log1p(y), model.predict(X))))


class ChosenForest(RegressorMixin, BaseEstimator):
    """Cells 29 (target half), 31, 40–59: five forests, the grid search, the refit."""

    def __init__(self, num_models: int = 5, n_estimators: int = 100, valid_size: float = 0.10,
                 random_state: int = 0) -> None:
        self.num_models = num_models
        self.n_estimators = n_estimators
        self.valid_size = valid_size
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y: Any) -> "ChosenForest":
        data = X.drop(DROP_FEATURES, axis=1)
        data[TARGET] = _fix_revenue(X, pd.Series(np.asarray(y), index=X.index))
        data = data.fillna(data.median())
        X_train, X_valid, y_train, y_valid = train_test_split(
            data.drop(TARGET, axis=1), data[TARGET], test_size=self.valid_size,
            random_state=self.random_state)
        forests = []
        for i in range(self.num_models):
            forest = RandomForestRegressor(n_estimators=self.n_estimators,
                                           random_state=self.num_models * self.random_state + i)
            forest.fit(X_train, np.log1p(y_train))
            forests.append((forest, _rmse(forest, X_valid, y_valid)))
        best_forest, best_rmse = sorted(forests, key=lambda x: x[1])[0]
        grid_rmse = forests[-1][1]
        if best_rmse < grid_rmse:
            model = best_forest
        else:
            grid = GridSearchCV(RandomForestRegressor(random_state=self.random_state), PARAM_GRID,
                                cv=10, scoring='neg_mean_squared_error', return_train_score=True)
            model = grid.fit(X_train, np.log1p(y_train)).best_estimator_
        self.grid_chosen_ = not best_rmse < grid_rmse
        model.fit(pd.concat([X_train, X_valid]), np.log1p(pd.concat([y_train, y_valid])))
        self.model_ = model
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        data = X.drop(DROP_FEATURES, axis=1)
        data = data.fillna(data.median())
        return np.expm1(self.model_.predict(data))


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    return Pipeline([("features", AuthorFeatures()), ("model", ChosenForest())])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    features = frame.drop(columns=[TARGET])
    pipeline.fit(features.loc[~test], frame.loc[~test, TARGET])
    predicted = pipeline.predict(features.loc[test])
    metric = np.sqrt(mean_squared_log_error(frame.loc[test, TARGET], np.clip(predicted, 0, None)))
    return RunResult(float(metric), frame.index[test].to_numpy(), predicted)
