"""CES adapter: Kaggle kernel dway88/feature-eng-feature-importance-random-forest (E70, 03.11.2026).

tmdb-box-office-prediction: a film's worldwide revenue, scored by RMSLE. The notebook's
random forest re-expressed as a scikit-learn Pipeline; the notebook is not executed.
Cell numbers are those of feature-eng-feature-importance-random-forest.ipynb.

  target   — log1p of the revenue (cell 11); predictions go back by expm1 (cell 118).
  features — the author's feature code, kept as written (cells 13–71): fastai's
             add_datepart on release_date (Year … Is_year_start and Elapsed, the date
             itself dropped); genre names one-hot (MultiLabelBinarizer); production
             companies seen more than 30 times, countries and spoken languages more
             than 10 times, keywords at least 30 times, one-hot; cast length; the names
             of the director, screenplay writer, director of photography, composer and
             art director, the director's gender and the crew length; flags for
             homepage, collection, tagline, overview and a non-zero budget, the lengths
             of tagline and overview; imdb_id, id, poster_path, overview, homepage,
             tagline, original_title and status dropped (title stays, as in cell 71).
             Each part is encoded on its own, as cell 112 does to the test: the count
             thresholds and the one-hot columns of the holdout come from the holdout.
             Then fastai's train_cats on the training part (text columns to ordered
             categories, cell 74), apply_cats on the holdout (cell 113) and proc_df
             (cells 77, 114): categories to codes + 1, numeric gaps filled with the
             training part's median with an `_na` flag; a numeric gap the training part
             did not have is filled with the holdout's own median, as proc_df does.
  model    — cells 79–108: of the training part, the first len − 600 rows fit (the
             last 600 are the author's validation and fit nothing); a forest of 40 trees
             (min_samples_leaf 10, max_features 0.5, oob_score) ranks the columns by
             impurity importance (cells 82, 85), the columns above 0.002 are kept in
             that order (cell 90), release_Month and release_Elapsed dropped (cell 104),
             and the final forest of 100 trees with the same settings is fitted on the
             same rows (cell 108) and predicts the holdout (cells 115–116).

fastai 0.7 (cell 2) is used only for add_datepart, train_cats, apply_cats, proc_df and
rf_feat_importance; their code (fastai/structured.py of 0.7.0) is restated here. Today's
pandas has no `Series.dt.week`; the ISO week of `dt.isocalendar()` replaces it, as
pandas documents.

The author seeds neither forest, so his own runs differ; here the run's model seed is
given to both. to_drop (cell 104) is the author's hand list, chosen by out-of-bag
scores on the first 2400 rows of the Kaggle train (cells 99–104); the markdown of
cell 103 names release_Week and release_Year, the code drops release_Month and
release_Elapsed, and the code is kept.

Not carried over: EDA, displays and plots (cells 6–9, 17, 36, 41, 57, 63, 67, 86, 89,
94, 98), forests and scores whose result the submission does not use (cell 78 on the
whole training part, print_score of cells 81, 82, 92 and 108, the refit of cell 92, the
out-of-bag checks of cells 99–104), the submission file (cells 117–120).

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
RMSLE on the revenue, predictions are revenues.
"""

import ast
import os
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from pandas.api.types import is_numeric_dtype, is_string_dtype
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_log_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MultiLabelBinarizer

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "dway88/feature-eng-feature-importance-random-forest"
COMPETITION = "tmdb-box-office-prediction"
TASK = "regression"
TARGET = "revenue"
METRIC = "rmsle"
MSS_COLUMNS = ("production_companies", "cast", "budget")  # 20.10/4
# The forests are built inside the wrapper; mpfi moves their settings by name (PPS).
MODEL_PARAMS = ("n_estimators", "min_samples_leaf", "max_features")
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))
TO_REMOVE = ['imdb_id', 'id', 'poster_path', 'overview', 'homepage', 'tagline', 'original_title', 'status']
TO_DROP = ['release_Month', 'release_Elapsed']
N_VALID = 600


# fastai 0.7.0, structured.py
def add_datepart(df: pd.DataFrame, fldname: str, drop: bool = True) -> None:
    fld = df[fldname]
    targ_pre = re.sub('[Dd]ate$', '', fldname)
    attr = ['Year', 'Month', 'Week', 'Day', 'Dayofweek', 'Dayofyear',
            'Is_month_end', 'Is_month_start', 'Is_quarter_end', 'Is_quarter_start', 'Is_year_end', 'Is_year_start']
    for n in attr:
        if n == 'Week':
            df[targ_pre + n] = fld.dt.isocalendar().week.astype(np.int64)
        else:
            df[targ_pre + n] = getattr(fld.dt, n.lower())
    df[targ_pre + 'Elapsed'] = fld.astype(np.int64) // 10 ** 9
    if drop:
        df.drop(fldname, axis=1, inplace=True)


def fix_missing(df: pd.DataFrame, col: pd.Series, name: str, na_dict: dict[str, Any]) -> dict[str, Any]:
    if is_numeric_dtype(col):
        if pd.isnull(col).sum() or (name in na_dict):
            df[name + '_na'] = pd.isnull(col)
            filler = na_dict[name] if name in na_dict else col.median()
            df[name] = col.fillna(filler)
            na_dict[name] = filler
    return na_dict


def proc_df(df: pd.DataFrame, na_dict: dict[str, Any]) -> pd.DataFrame:
    df = df.copy()
    for n, c in list(df.items()):
        na_dict = fix_missing(df, c, n, na_dict)
    for n, c in list(df.items()):
        if not is_numeric_dtype(c):
            df[n] = c.cat.codes + 1
    return pd.get_dummies(df, dummy_na=True)


# the author's cells 19–69
def convertStringToList(strVal: Any) -> list[Any]:
    if type(strVal) is not str:
        return []
    return ast.literal_eval(strVal)


def formatDictColumnAndExtractNames(strVal: Any) -> list[Any]:
    return [x['name'] for x in convertStringToList(strVal)]


def _one_hot(df: pd.DataFrame, column: str, prefix: str, keep: Any = None) -> pd.DataFrame:
    df[column] = df[column].apply(formatDictColumnAndExtractNames)
    if keep is not None:
        count = df[column].apply(pd.Series).stack().value_counts()
        to_keep = count[keep(count)].keys()
        df[column] = df[column].apply(lambda x: list(filter(lambda i: i in to_keep, x)))
    mlb = MultiLabelBinarizer()
    return df.join(pd.DataFrame(mlb.fit_transform(df.pop(column)),
                                columns=list(map(lambda x: prefix + x, mlb.classes_)),
                                index=df.index))


def formatDictColumnAndExtractJobName(strVal: Any, job: str) -> Any:
    jobItem = (list(filter(lambda lst: lst['job'] == job, convertStringToList(strVal))) or [None])[0]
    return jobItem['name'] if type(jobItem) is dict else None


def formatDictColumnAndExtractDirectorGender(strVal: Any) -> Any:
    directorItem = (list(filter(lambda lst: lst['job'] == 'Director', convertStringToList(strVal))) or [None])[0]
    return directorItem['gender'] if type(directorItem) is dict else None


def engineer(X: pd.DataFrame) -> pd.DataFrame:
    df = X.copy()
    df['release_date'] = pd.to_datetime(df['release_date'])
    add_datepart(df, 'release_date')
    df = _one_hot(df, 'genres', 'genre_')
    df = _one_hot(df, 'production_companies', 'prod_company_', lambda c: c > 30)
    df = _one_hot(df, 'production_countries', 'prod_country_', lambda c: c > 10)
    df = _one_hot(df, 'spoken_languages', 'spoken_language_', lambda c: c > 10)
    df = _one_hot(df, 'Keywords', 'keyword_', lambda c: c >= 30)
    df['cast_len'] = df['cast'].apply(formatDictColumnAndExtractNames).apply(lambda x: len(x))
    df.drop(['cast'], axis=1, inplace=True)
    for column, job in (('director', 'Director'), ('screenplay', 'Screenplay'),
                        ('director_of_photography', 'Director of Photography'),
                        ('original_music_composer', 'Original Music Composer'),
                        ('art_director', 'Art Direction')):
        df[column] = df['crew'].apply(formatDictColumnAndExtractJobName, args=(job,))
    df['director_gender'] = df['crew'].apply(formatDictColumnAndExtractDirectorGender)
    df['crew'] = df['crew'].apply(formatDictColumnAndExtractNames)
    df['crew_len'] = df['crew'].apply(lambda x: len(x))
    df.drop(['crew'], axis=1, inplace=True)
    df['has_homepage'] = df['homepage'].apply(lambda x: isinstance(x, str))
    df['belongs_to_collection'] = df['belongs_to_collection'].apply(lambda x: isinstance(x, str))
    df['has_tagline'] = df['tagline'].apply(lambda x: isinstance(x, str))
    df['tagline_len'] = df['tagline'].apply(lambda x: len(x) if isinstance(x, str) else 0)
    df['has_overview'] = df['overview'].apply(lambda x: isinstance(x, str))
    df['overview_len'] = df['overview'].apply(lambda x: len(x) if isinstance(x, str) else 0)
    df['has_budget'] = df['budget'].apply(lambda x: x > 0)
    df.drop(TO_REMOVE, axis=1, inplace=True)
    return df


class AuthorFeatures(BaseEstimator, TransformerMixin):
    """Cells 13–77 and 112–114: each part engineered on its own, categories and fillers of the training part."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorFeatures":
        df = engineer(X)
        self.categories_ = {n: c.astype('category').cat.categories for n, c in df.items() if is_string_dtype(c)}
        self.na_dict_: dict[str, Any] = {}
        proc_df(self._cats(df), self.na_dict_)
        return self

    def _cats(self, df: pd.DataFrame) -> pd.DataFrame:
        for n, c in df.items():
            if n in self.categories_:
                df[n] = pd.Categorical(c, categories=self.categories_[n], ordered=True)
        return df

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return proc_df(self._cats(engineer(X)), dict(self.na_dict_))


class AuthorForest(RegressorMixin, BaseEstimator):
    """Cells 79–108: importance selection and the final forest on the rows before the last 600."""

    def __init__(self, n_valid: int = N_VALID, n_estimators: int = 100, min_samples_leaf: int = 10,
                 max_features: float = 0.5, threshold: float = 0.002, random_state: int = 0) -> None:
        self.n_valid = n_valid
        self.n_estimators = n_estimators
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.threshold = threshold
        self.random_state = random_state

    def _forest(self, n_estimators: int) -> RandomForestRegressor:
        return RandomForestRegressor(n_estimators=n_estimators, min_samples_leaf=self.min_samples_leaf,
                                     max_features=self.max_features, n_jobs=N_JOBS, oob_score=True,
                                     random_state=self.random_state)

    def fit(self, X: pd.DataFrame, y: Any) -> "AuthorForest":
        n_trn = len(X) - self.n_valid
        X_train, y_train = X[:n_trn], np.asarray(y)[:n_trn]
        ranker = self._forest(40).fit(X_train, y_train)
        fi = pd.DataFrame({'cols': X.columns, 'imp': ranker.feature_importances_}).sort_values('imp', ascending=False)
        to_keep = fi[fi.imp > self.threshold].cols
        self.columns_ = [c for c in to_keep if c not in TO_DROP]
        if len(self.columns_) != len(to_keep) - len(TO_DROP):
            raise KeyError(f"{TO_DROP} not all among the kept columns")
        self.model_ = self._forest(self.n_estimators).fit(X_train[self.columns_], y_train)
        # Threads add the trees' predictions in the order they finish, which moves the last
        # bits of the sum between runs; one thread keeps a repeat identical.
        self.model_.set_params(n_jobs=1)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.model_.predict(X[self.columns_])


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    return Pipeline([("features", AuthorFeatures()), ("model", AuthorForest())])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    features = frame.drop(columns=[TARGET])
    pipeline.fit(features.loc[~test], np.log1p(frame.loc[~test, TARGET]))
    predicted = np.expm1(pipeline.predict(features.loc[test]))
    metric = np.sqrt(mean_squared_log_error(frame.loc[test, TARGET], np.clip(predicted, 0, None)))
    return RunResult(float(metric), frame.index[test].to_numpy(), predicted)
