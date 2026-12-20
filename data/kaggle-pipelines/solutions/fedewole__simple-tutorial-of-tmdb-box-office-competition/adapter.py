"""CES adapter: Kaggle kernel fedewole/simple-tutorial-of-tmdb-box-office-competition (E70, 05.11.2026).

tmdb-box-office-prediction: a film's worldwide revenue, scored by RMSLE. The notebook's
blend of XGBoost, LightGBM and CatBoost re-expressed as a scikit-learn Pipeline; the
notebook is not executed. Cell numbers are those of the .ipynb in original/.

  features — the author's feature code, kept as written (cells 8, 20–63), over the
             training part and the holdout together, as the author concatenates train
             and test (cell 8, test index shifted by 3000): JSON columns parsed with
             ast.literal_eval into name lists (cells 20, 22), length and word counts
             (cell 26), homepage/collection/tagline/title/status flags (cell 28), date
             parts of release_date (cell 30), the first six actors and the director,
             producer and executive producer lists (cells 32, 34), dropped text columns
             (cell 36), empty lists and zeros for gaps (cells 41, 43), three popularity
             ratios (cell 45), log1p for skew > 10 and boxcox1p(0.15) for 2.5 < skew <= 10,
             the skew measured over both parts (cells 50, 52), release_year label encoded
             over both parts (cell 58), and MultiLabelBinarizer dummies of ten list
             columns, keeping an entry only when it appears more often than the author's
             limits [4,0,0,35,10,40,10,5,10,12] over both parts (cell 63; original_language
             is a string, so it is binarized by letters — kept).
  target   — boxcox1p(revenue, 0.2) (cell 14), inverted by inv_boxcox1p after the blend
             (cell 91).
  model    — XGBRegressor (depth 5, lr 0.1, 2000 trees, reg:linear, gamma 1.45, verbosity 3,
             subsample 0.7, colsample_bytree 0.8, colsample_bylevel 0.5; cell 69),
             LGBMRegressor (10000 trees, lr 0.01, 20 leaves, min_child_samples 100 and
             the author's bagging/feature fraction settings as written; cell 70),
             CatBoostRegressor (10000 iterations, lr 0.01, depth 5, colsample_bylevel 0.7,
             bagging_temperature 0.2, early_stopping_rounds 200 without an eval set;
             cell 71), each fitted on the whole training part (cells 81–83) and blended
             0.333334/0.333333/0.333333 (cells 85, 89, 91). LightGBM predicts from the
             DataFrame, XGBoost from its values, as in cell 89; CatBoost from the values
             (see below).

Seeds: the author seeds none of the three, so the run's seed s offsets the library defaults:
xgboost seed s and CatBoost seed s (both default to 0), LightGBM data_random_seed 1+s,
feature_fraction_seed 2+s, bagging_seed 3+s, drop_seed 4+s, objective_seed 5+s, extra_seed 6+s
(random_state would derive all of them from s, and seed 0 would not be the author's run).

Not carried over: train.info and the missing-value prints (cells 5, 39, 47, 54, 64, 66),
distribution plots (cells 11, 12, 16, 56, 86, 87), the cross-validation helper whose calls
are commented out (cells 74–77), the training-set scores (cells 80–85: printed, never
used by the submission) and the submission file (cell 91).

Behaviour on today's libraries (20.10/7), the same as the E71 check gives the original:
strings are object columns, as pandas read them in 2019 (pandas 3 strings refuse the list
values of cell 20); the homepage flag of cell 28 is made int64 by infer_objects, as the
author's pandas did in fillna (pandas 3 keeps it object and LightGBM refuses it in cell 89);
CatBoost predicts from the values it was fitted on, since CatBoost 1.2 refuses the
duplicate dummy names of cell 63 (an actor who also directs); reg:linear only warns.
release_date (m/d/yy) is parsed by dateutil, whose two-digit years fall within 50 years of
the year of the run; the window is fixed at 2026 here and in the original (06.11 aj), so
'69'-'75' are 2069-2075 and '76' stays 1976 whatever the date of the run.

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), a fifth of
the rows; RMSLE of the inverted blend, clipped at 0 as tools/compare.py scores it.
"""

import ast
import os
from pathlib import Path
from typing import Any

import catboost as cat
import dateutil.parser
import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.special import boxcox1p, inv_boxcox1p
from scipy.stats import skew as scipy_skew
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin
from sklearn.metrics import mean_squared_log_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, MultiLabelBinarizer

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "fedewole/simple-tutorial-of-tmdb-box-office-competition"
COMPETITION = "tmdb-box-office-prediction"
TASK = "regression"
TARGET = "revenue"
METRIC = "rmsle"
MSS_COLUMNS = ("production_companies", "cast", "budget")  # 20.10/4
# The three boosters are built inside fit; mpfi moves these settings by name (PPS).
MODEL_PARAMS = ("xgb_max_depth", "lgb_num_leaves", "cat_depth")
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))
FEATURES_TO_FIX = ["belongs_to_collection", "genres", "production_companies",
                   "production_countries", "Keywords"]
TO_EMPTY_LIST = ["belongs_to_collection", "Keywords", "production_companies", "production_countries",
                 "Director", "Producer", "Executive Producer", "cast", "genres"]
TO_ZERO = ["runtime", "release_month", "release_year", "release_wd", "release_quarter", "release_day"] + \
    ["Keywords_len", "production_companies_len", "production_countries_len", "crew_len", "cast_len",
     "genres_len", "tagline_word_count", "overview_word_count", "title_word_count"]
TO_DUMMY = ["belongs_to_collection", "genres", "original_language", "production_companies",
            "production_countries", "Keywords", "cast", "Director", "Producer", "Executive Producer"]
LIMITS = [4, 0, 0, 35, 10, 40, 10, 5, 10, 12]
BLEND = np.array([0.333334, 0.333333, 0.333333])


class YearWindow2026(dateutil.parser.parserinfo):
    """dateutil reads the clock for its two-digit-year window; the features must not (06.11 aj)."""

    def __init__(self) -> None:
        super().__init__()
        self._year = 2026
        self._century = 2000


YEAR_WINDOW = YearWindow2026()


def _author_features(df: pd.DataFrame) -> pd.DataFrame:
    for feature in FEATURES_TO_FIX:
        df.loc[df[feature].notnull(), feature] = \
            df.loc[df[feature].notnull(), feature].apply(lambda x: ast.literal_eval(x)) \
            .apply(lambda x: [y["name"] for y in x])
    df.loc[df["cast"].notnull(), "cast"] = df.loc[df["cast"].notnull(), "cast"].apply(lambda x: ast.literal_eval(x))
    df.loc[df["crew"].notnull(), "crew"] = df.loc[df["crew"].notnull(), "crew"].apply(lambda x: ast.literal_eval(x))

    df["cast_len"] = df.loc[df["cast"].notnull(), "cast"].apply(lambda x: len(x))
    df["crew_len"] = df.loc[df["crew"].notnull(), "crew"].apply(lambda x: len(x))
    df["production_companies_len"] = df.loc[df["production_companies"].notnull(), "production_companies"] \
        .apply(lambda x: len(x))
    df["production_countries_len"] = df.loc[df["production_countries"].notnull(), "production_countries"] \
        .apply(lambda x: len(x))
    df["Keywords_len"] = df.loc[df["Keywords"].notnull(), "Keywords"].apply(lambda x: len(x))
    df["genres_len"] = df.loc[df["genres"].notnull(), "genres"].apply(lambda x: len(x))
    df['original_title_letter_count'] = df['original_title'].str.len()
    df['original_title_word_count'] = df['original_title'].str.split().str.len()
    df['title_word_count'] = df['title'].str.split().str.len()
    df['overview_word_count'] = df['overview'].str.split().str.len()
    df['tagline_word_count'] = df['tagline'].str.split().str.len()

    df.loc[df["homepage"].notnull(), "homepage"] = 1
    # pandas 3 no longer downcasts an object column in fillna; the author's pandas made it int64.
    df["homepage"] = df["homepage"].fillna(0).infer_objects()
    df["in_collection"] = 1
    df.loc[df["belongs_to_collection"].isnull(), "in_collection"] = 0
    df["has_tagline"] = 1
    df.loc[df["tagline"].isnull(), "has_tagline"] = 0
    df["title_different"] = 1
    df.loc[df["title"] == df["original_title"], "title_different"] = 0
    df["isReleased"] = 1
    df.loc[df["status"] != "Released", "isReleased"] = 0

    release_date = pd.to_datetime(df["release_date"].map(
        lambda value: dateutil.parser.parse(value, parserinfo=YEAR_WINDOW), na_action="ignore"))
    df["release_year"] = release_date.dt.year
    df["release_month"] = release_date.dt.month
    df["release_day"] = release_date.dt.day
    df["release_wd"] = release_date.dt.dayofweek
    df["release_quarter"] = release_date.dt.quarter

    df.loc[df["cast"].notnull(), "cast"] = df.loc[df["cast"].notnull(), "cast"] \
        .apply(lambda x: [y["name"] for y in x if y["order"] < 6])
    df["Director"] = [[] for i in range(df.shape[0])]
    df["Producer"] = [[] for i in range(df.shape[0])]
    df["Executive Producer"] = [[] for i in range(df.shape[0])]
    df["Director"] = df.loc[df["crew"].notnull(), "crew"] \
        .apply(lambda x: [y["name"] for y in x if y["job"] == "Director"])
    df["Producer"] = df.loc[df["crew"].notnull(), "crew"] \
        .apply(lambda x: [y["name"] for y in x if y["job"] == "Producer"])
    df["Executive Producer"] = df.loc[df["crew"].notnull(), "crew"] \
        .apply(lambda x: [y["name"] for y in x if y["job"] == "Executive Producer"])
    df = df.drop(["imdb_id", "original_title", "overview", "poster_path", "tagline", "status", "title",
                  "spoken_languages", "release_date", "crew"], axis=1)

    for feature in TO_EMPTY_LIST:
        df[feature] = df[feature].apply(lambda d: d if isinstance(d, list) else [])
    for feat in TO_ZERO:
        df[feat] = df[feat].fillna(0)
    df['_budget_popularity_ratio'] = df['budget'] / df['popularity']
    df['_releaseYear_popularity_ratio'] = df['release_year'] / df['popularity']
    df['_releaseYear_popularity_ratio2'] = df['popularity'] / df['release_year']

    numeric = [feat for feat in df.columns if df[feat].dtype != "object"]
    skewness = df[numeric].apply(lambda x: scipy_skew(x)).sort_values(ascending=False)
    skew = skewness[skewness > 2.5]
    high_skew = skew[skew > 10].index
    medium_skew = skew[skew <= 10].index
    for feat in high_skew:
        df[feat] = np.log1p(df[feat])
    for feat in medium_skew:
        df[feat] = boxcox1p(df[feat], 0.15)

    lbl = LabelEncoder()
    lbl.fit(df["release_year"].values)
    df["release_year"] = lbl.transform(df["release_year"].values)

    for i, feat in enumerate(TO_DUMMY):
        mlb = MultiLabelBinarizer()
        s = df[feat]
        x = pd.DataFrame(mlb.fit_transform(s), columns=mlb.classes_, index=df.index)
        y = pd.DataFrame(mlb.fit_transform(s), columns=mlb.classes_, index=df.index).sum().sort_values(ascending=False)
        rare_entries = y[y <= LIMITS[i]].index
        x = x.drop(rare_entries, axis=1)
        df = df.drop(feat, axis=1)
        df = pd.concat([df, x], axis=1, sort=False)
    return df


class AuthorFeatures(BaseEstimator, TransformerMixin):
    """Cells 8–63 over every row at once: the training part first, the holdout after."""

    def __init__(self, first_part: int = 0) -> None:
        self.first_part = first_part

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorFeatures":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.astype({c: object for c in X.columns if pd.api.types.is_string_dtype(X[c])})
        cut = self.first_part or len(df)
        # Cell 8: train keeps 0..n-1, test is shifted by 3000; only uniqueness matters.
        df = df.set_axis(np.r_[np.arange(cut), np.arange(len(df) - cut) + 3000])
        return _author_features(df.drop(columns=["id"], errors="ignore"))


class Blend(RegressorMixin, BaseEstimator):
    """Cells 69–91: XGBoost, LightGBM and CatBoost on the Box-Cox target, blended."""

    def __init__(self, random_state: int = 0, xgb_max_depth: int = 5, lgb_num_leaves: int = 20,
                 cat_depth: int = 5) -> None:
        self.random_state = random_state
        self.xgb_max_depth = xgb_max_depth
        self.lgb_num_leaves = lgb_num_leaves
        self.cat_depth = cat_depth

    def fit(self, X: pd.DataFrame, y: Any) -> "Blend":
        self.xgb_ = xgb.XGBRegressor(max_depth=self.xgb_max_depth, learning_rate=0.1, n_estimators=2000,
                                     objective='reg:linear', gamma=1.45, verbosity=3,
                                     subsample=0.7, colsample_bytree=0.8, colsample_bylevel=0.50,
                                     random_state=self.random_state, n_jobs=N_JOBS)
        self.lgb_ = lgb.LGBMRegressor(n_estimators=10000, objective="regression", metric="rmse",
                                      num_leaves=self.lgb_num_leaves, min_child_samples=100,
                                      learning_rate=0.01, bagging_fraction=0.8, feature_fraction=0.8,
                                      bagging_frequency=1, subsample=.9, colsample_bytree=.9,
                                      use_best_model=True, data_random_seed=1 + self.random_state,
                                      feature_fraction_seed=2 + self.random_state,
                                      bagging_seed=3 + self.random_state, drop_seed=4 + self.random_state,
                                      objective_seed=5 + self.random_state, extra_seed=6 + self.random_state,
                                      n_jobs=N_JOBS)
        self.cat_ = cat.CatBoostRegressor(iterations=10000, learning_rate=0.01, depth=self.cat_depth,
                                          eval_metric='RMSE', colsample_bylevel=0.7,
                                          bagging_temperature=0.2, metric_period=None,
                                          early_stopping_rounds=200, random_seed=self.random_state,
                                          thread_count=N_JOBS, allow_writing_files=False)
        values = X.values
        self.lgb_.fit(values, y)
        self.xgb_.fit(values, y)
        self.cat_.fit(values, y, verbose=False)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        lgb_pred = self.lgb_.predict(X)
        xgb_pred = self.xgb_.predict(X.values)
        # CatBoost 1.2 refuses the duplicate dummy names (an actor who also directs); fitted on values.
        cat_pred = self.cat_.predict(X.values)
        return inv_boxcox1p((xgb_pred * BLEND[0] + lgb_pred * BLEND[1] + cat_pred * BLEND[2]), 0.2)


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    return Pipeline([("features", AuthorFeatures()), ("model", Blend())])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    train, held = frame.loc[~test], frame.loc[test]
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    if "features" in pipeline.named_steps:
        pipeline.set_params(features__first_part=len(train))
    prepare, model = pipeline[:-1], pipeline.steps[-1][1]
    features = prepare.fit_transform(pd.concat([train, held]).drop(columns=[TARGET]))
    model.fit(features.iloc[:len(train)], boxcox1p(train[TARGET].reset_index(drop=True), 0.2))
    predicted = model.predict(features.iloc[len(train):])
    metric = np.sqrt(mean_squared_log_error(held[TARGET], np.clip(predicted, 0, None)))
    return RunResult(float(metric), held.index.to_numpy(), predicted)
