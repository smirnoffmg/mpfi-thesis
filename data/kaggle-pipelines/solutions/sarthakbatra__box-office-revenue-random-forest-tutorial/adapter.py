"""CES adapter: Kaggle kernel sarthakbatra/box-office-revenue-random-forest-tutorial (E70, 05.11.2026).

tmdb-box-office-prediction: a film's worldwide box office revenue. The notebook's last
submission re-expressed as a scikit-learn Pipeline; the notebook is not executed. Cell
numbers are those of box-office-revenue-random-forest-tutorial.ipynb.

  corrections — cell 9: budgets and revenues of 44 training ids replaced by values typed
                in by hand "based on Discussion forums" (cell 8), applied in the author's
                order to the training part only, as the author applies them to `train`;
                the revenue fixes go to the target (`run`). Cell 10 fixes budgets of
                Kaggle test ids (3033 and up), none of which is in our holdout: no effect.
  features    — the author's feature code, kept as written (cells 40–72): the columns
                of cell 40; zero budgets filled with the median of the training part's
                positive budgets and flagged (cells 42–44); original_language and status
                label encoded over training and test rows together, a missing test
                status set to 'Released' (cells 46–50); homepage set to 0 where missing
                and then to 1 where not missing, which after the first line is every row,
                so the column is the constant 1 (cell 53, kept); zero or missing runtimes
                filled with the training part's median runtime and flagged (cells
                55–57); a missing test release date set to 10/19/2001 (cell 62); nine
                date parts, dates after 2017 moved back a century (cell 63); the six JSON
                columns parsed with eval, replaced by their length, the collection name
                label encoded over training and test rows together (cells 67–72);
                overview word count; three rounded ratios (cell 72).
  model       — the ensemble of cells 115–124 on log1p of the revenue (cell 29), all
                three fitted on the same 90 % of the training part (train_test_split
                test_size 0.1, random_state 42, cell 77): RandomForestRegressor(20 trees,
                min_samples_leaf 4, max_features 0.3, oob_score, cell 110);
                XGBRegressor(50000 trees, lr 0.001, depth 6, subsample 0.3,
                colsample_bytree 0.2) stopping after 500 rounds on RMSE of the other 10 %
                (cells 115–116); LightGBM gbdt regression (depth 4, lr 0.001,
                feature_fraction 0.3, bagging_fraction 1, bagging_freq 1, up to 50000
                rounds) stopping after 500 rounds on the same 10 % (cells 118–119); the
                submission is the rounded mean of the three expm1 predictions (cells
                123–124).

The last submission is the ensemble (cell 126; 21.10/1: the notebook writes three and
names none as chosen); the title names the forest, which is one of its three members.
Seeds: the forest's random_state 42 becomes the run's model seed; XGBoost (default seed 0)
and LightGBM (default seeds 2/3/1) get the run's seed in place of the library default,
the original gets 42 for both in the E71 check; the split's random_state 42 stays fixed.
The forest fits on CES_N_JOBS threads and predicts with one, so two runs of a seed sum
the trees alike.

Behaviour on today's libraries (20.10/7), as the E71 check gives the original:
strings are object columns, as pandas read them in 2019 (pandas 3 refuses the int 0 in
the string column homepage); homepage is cast to int: since pandas 1.3 a loc
assignment to every row keeps the object dtype, where the author's pandas replaced the
column (LightGBM refuses an object column); Series.dt.week no longer exists, the ISO
week comes from dt.isocalendar().week; XGBoost takes early stopping and the metric on
the estimator, LightGBM takes them as callbacks.

Not carried over: EDA and plots (cells 3–25, 99, 121), the budget-only linear regression
and its submission (cells 32–37), the tutorial forests of cells 81–108 and the tree
export (cell 86) — they print scores and feed nothing into the last submission.

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
RMSLE (the competition's), predictions are revenues.
"""

import os
from datetime import timedelta
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_log_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "sarthakbatra/box-office-revenue-random-forest-tutorial"
COMPETITION = "tmdb-box-office-prediction"
TASK = "regression"
TARGET = "revenue"
METRIC = "rmsle"
MSS_COLUMNS = ("production_companies", "cast", "budget")  # 20.10/4
# The three models are built inside the ensemble's fit, out of mpfi's reach.
MODEL_PARAMS = ("min_samples_leaf", "max_depth")
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))

# Cell 9, in the author's order (ids 470, 513, 797, 850 and 2696 are set twice; the last wins).
FIXES = [
    (16, 'revenue', 192864), (90, 'budget', 30000000), (118, 'budget', 60000000),
    (149, 'budget', 18000000), (313, 'revenue', 12000000), (451, 'revenue', 12000000),
    (464, 'budget', 20000000), (470, 'budget', 13000000), (513, 'budget', 930000),
    (797, 'budget', 8000000), (819, 'budget', 90000000), (850, 'budget', 90000000),
    (1007, 'budget', 2), (1112, 'budget', 7500000), (1131, 'budget', 4300000),
    (1359, 'budget', 10000000), (1542, 'budget', 1), (1570, 'budget', 15800000),
    (1571, 'budget', 4000000), (1714, 'budget', 46000000), (1721, 'budget', 17500000),
    (1865, 'revenue', 25000000), (1885, 'budget', 12), (2091, 'budget', 10),
    (2268, 'budget', 17500000), (2491, 'budget', 6), (2602, 'budget', 31000000),
    (2612, 'budget', 15000000), (2696, 'budget', 10000000), (2801, 'budget', 10000000),
    (335, 'budget', 2), (348, 'budget', 12), (470, 'budget', 13000000),
    (513, 'budget', 1100000), (640, 'budget', 6), (696, 'budget', 1),
    (797, 'budget', 8000000), (850, 'budget', 1500000), (1199, 'budget', 5),
    (1282, 'budget', 9), (1347, 'budget', 1), (1755, 'budget', 2), (1801, 'budget', 5),
    (1918, 'budget', 592), (2033, 'budget', 4), (2118, 'budget', 344),
    (2252, 'budget', 130), (2256, 'budget', 1), (2696, 'budget', 10000000),
]
RF_COLS = ['budget', 'original_language', 'popularity', 'release_date', 'runtime', 'status',
           'homepage', 'overview']
JSON_COLS = ['production_companies', 'production_countries', 'cast', 'crew', 'Keywords',
             'belongs_to_collection']
LGB_PARAMS = {'boosting_type': 'gbdt', 'objective': 'regression', 'metric': {'l2_root'},
              'max_depth': 4, 'learning_rate': 0.001, 'feature_fraction': 0.3,
              'bagging_fraction': 1, 'bagging_freq': 1}


def correct(df: pd.DataFrame, columns: tuple[str, ...]) -> pd.DataFrame:
    df = df.copy()
    for id_, column, value in FIXES:
        if column in columns:
            df.loc[df['id'] == id_, column] = value
    return df


def fill_budget(df: pd.DataFrame, median_budget: float) -> pd.DataFrame:
    df['budget_is_median'] = 0
    df.loc[df.budget == 0, 'budget_is_median'] = 1
    df.loc[df.budget == 0, 'budget'] = median_budget
    return df


def fill_runtime(df: pd.DataFrame, median_runtime: float) -> pd.DataFrame:
    df['runtime_is_median'] = 0
    df.loc[df.runtime == 0, 'runtime_is_median'] = 1
    df.loc[df.runtime.isnull() == True, 'runtime_is_median'] = 1  # noqa: E712
    df.loc[df.runtime == 0, 'runtime'] = median_runtime
    df.loc[df.runtime.isnull() == True, 'runtime'] = median_runtime  # noqa: E712
    return df


def add_date_features(df: pd.DataFrame, col: str, prefix: str) -> pd.DataFrame:
    df[col] = pd.to_datetime(df[col])
    future = df[col] > pd.Timestamp(year=2017, month=12, day=31)
    df.loc[future, col] -= timedelta(days=365.25 * 100)
    df[prefix + '_day_of_week'] = df[col].dt.dayofweek
    df[prefix + '_day_of_year'] = df[col].dt.dayofyear
    df[prefix + '_month'] = df[col].dt.month
    df[prefix + '_year'] = df[col].dt.year
    df[prefix + '_day'] = df[col].dt.day
    df[prefix + '_is_year_end'] = df[col].dt.is_year_end
    df[prefix + '_is_year_start'] = df[col].dt.is_year_start
    df[prefix + '_week'] = df[col].dt.isocalendar().week
    df[prefix + '_quarter'] = df[col].dt.quarter
    df.drop(col, axis=1, inplace=True)
    return df


def get_dictionary(s: Any) -> Any:
    try:
        d = eval(s)
    except Exception:
        d = {}
    return d


def author_features(train: pd.DataFrame, test: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Cells 40–72 on the training part (`train`) and the rows to predict (`test`)."""
    rf_train = train[RF_COLS].copy()
    rf_test = test[RF_COLS].copy()
    median_budget = rf_train[rf_train['budget'] > 0]['budget'].median()
    rf_train = fill_budget(rf_train, median_budget)
    rf_test = fill_budget(rf_test, median_budget)
    rf_combined = pd.concat([rf_train, rf_test], sort=False)
    le = LabelEncoder()
    le.fit(rf_combined['original_language'])
    rf_train['original_language'] = le.transform(rf_train['original_language'])
    rf_test['original_language'] = le.transform(rf_test['original_language'])
    rf_test.loc[rf_test['status'].isnull() == True, 'status'] = 'Released'  # noqa: E712
    rf_combined.loc[rf_combined['status'].isnull() == True, 'status'] = 'Released'  # noqa: E712
    le = LabelEncoder()
    le.fit(rf_combined['status'])
    rf_train['status'] = le.transform(rf_train['status'])
    rf_test['status'] = le.transform(rf_test['status'])
    for df in (rf_train, rf_test):
        df.loc[df['homepage'].isnull() == True, 'homepage'] = 0  # noqa: E712
        df.loc[df['homepage'].isnull() == False, 'homepage'] = 1  # noqa: E712
        df['homepage'] = df['homepage'].astype(int)
    median_runtime = rf_train['runtime'].median()
    rf_train = fill_runtime(rf_train, median_runtime)
    rf_test = fill_runtime(rf_test, median_runtime)
    rf_test.loc[rf_test['release_date'].isnull() == True, 'release_date'] = '10/19/2001'  # noqa: E712
    rf_train = add_date_features(rf_train, 'release_date', 'release')
    rf_test = add_date_features(rf_test, 'release_date', 'release')
    for col in JSON_COLS:
        rf_train[col] = train[col]
        rf_train[col] = rf_train[col].apply(lambda x: get_dictionary(x))
        rf_test[col] = test[col]
        rf_test[col] = rf_test[col].apply(lambda x: get_dictionary(x))
    for col in JSON_COLS:
        if col == 'belongs_to_collection':
            rf_train['collection_name'] = rf_train[col].apply(lambda row: row[0]['name'] if row != {} else '0')
            rf_test['collection_name'] = rf_test[col].apply(lambda row: row[0]['name'] if row != {} else '0')
            rf_combined = pd.concat([rf_train, rf_test], sort=False)
            le = LabelEncoder()
            le.fit(rf_combined['collection_name'])
            rf_train['collection_name'] = le.transform(rf_train['collection_name'])
            rf_test['collection_name'] = le.transform(rf_test['collection_name'])
        rf_train[col] = rf_train[col].apply(lambda row: 0 if row is None else len(row))
        rf_test[col] = rf_test[col].apply(lambda row: 0 if row is None else len(row))
    out = []
    for df in (rf_train, rf_test):
        df['overview_wordcount'] = df['overview'].str.split().str.len()
        df.drop('overview', axis=1, inplace=True)
        df.loc[df['overview_wordcount'].isnull() == True, 'overview_wordcount'] = 0  # noqa: E712
        out.append(df)
    for df in out:
        df['_budget_runtime_ratio'] = np.round(df['budget'] / df['runtime'], 2)
        df['_budget_year_ratio'] = np.round(df['budget'] / (df['release_year'] * df['release_year']), 2)
        df['_releaseYear_popularity_ratio'] = np.round(df['release_year'] / df['popularity'], 2)
    return out[0], out[1]


class AuthorFeatures(BaseEstimator, TransformerMixin):
    """Cells 9 and 40–72 over every row; rows before `first_part` are the training part."""

    def __init__(self, first_part: int = 0) -> None:
        self.first_part = first_part

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorFeatures":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.astype({c: object for c in X.columns if pd.api.types.is_string_dtype(X[c])})
        cut = self.first_part or len(X)
        train = correct(X.iloc[:cut], ('budget',)).reset_index(drop=True)
        test = X.iloc[cut:].reset_index(drop=True)
        rf_train, rf_test = author_features(train, test)
        return pd.concat([rf_train, rf_test], ignore_index=True)


class AuthorEnsemble(RegressorMixin, BaseEstimator):
    """Cells 77, 110, 115–124: forest, XGBoost and LightGBM on one 90/10 split, mean of expm1."""

    def __init__(self, min_samples_leaf: int = 4, max_depth: int = 6, random_state: int = 0) -> None:
        self.min_samples_leaf = min_samples_leaf
        self.max_depth = max_depth
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y: Any) -> "AuthorEnsemble":
        X_train, X_valid, y_train, y_valid = train_test_split(
            X, pd.Series(np.asarray(y)), test_size=0.1, random_state=42)
        self.rf_ = RandomForestRegressor(n_estimators=20, min_samples_leaf=self.min_samples_leaf,
                                         max_features=0.3, n_jobs=N_JOBS, oob_score=True,
                                         random_state=self.random_state)
        self.rf_.fit(X_train, y_train)
        self.rf_.set_params(n_jobs=1)
        self.xgb_ = xgb.XGBRegressor(n_estimators=50000, learning_rate=0.001, max_depth=self.max_depth,
                                     subsample=0.3, colsample_bytree=0.2, n_jobs=N_JOBS,
                                     random_state=self.random_state, eval_metric='rmse',
                                     early_stopping_rounds=500)
        self.xgb_.fit(X_train.values, y_train.values,
                      eval_set=[(X_train.values, y_train.values), (X_valid.values, y_valid.values)],
                      verbose=False)
        lgb_train = lgb.Dataset(X_train, y_train)
        lgb_eval = lgb.Dataset(X_valid, y_valid, reference=lgb_train)
        params = {**LGB_PARAMS, 'seed': self.random_state, 'num_threads': N_JOBS, 'verbose': -1}
        self.gbm_ = lgb.train(params, lgb_train, valid_sets=lgb_eval, num_boost_round=50000,
                              callbacks=[lgb.early_stopping(500, verbose=False)])
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        predictions = (np.expm1(self.rf_.predict(X)) + np.expm1(self.xgb_.predict(X.values))
                       + np.expm1(self.gbm_.predict(X.values)))
        predictions /= 3
        return np.round(predictions)


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    return Pipeline([("features", AuthorFeatures()), ("model", AuthorEnsemble())])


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
    y = np.log1p(correct(train, (TARGET,))[TARGET].to_numpy())
    model.fit(fit_rows, y)
    predicted = model.predict(held_rows)
    metric = np.sqrt(mean_squared_log_error(held[TARGET].to_numpy(), np.clip(predicted, 0, None)))
    return RunResult(float(metric), held.index.to_numpy(), predicted)
