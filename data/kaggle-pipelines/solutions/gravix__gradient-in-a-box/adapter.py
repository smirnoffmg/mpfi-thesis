"""CES adapter: Kaggle kernel gravix/gradient-in-a-box (E70, 02.11.2026).

tmdb-box-office-prediction: the box-office revenue of a film. The notebook's LightGBM
model re-expressed as a scikit-learn Pipeline; the notebook is not executed. Cell numbers
are those of gradient-in-a-box.ipynb.

  features — the author's feature code, fitted on the training part and applied to the
             rows predicted, as the author fits on train and applies to test:
             JSON columns parsed (cell 6); names of collection, genres, countries,
             companies, languages, keywords, cast and crew as space-joined tokens (cell 8);
             tokens seen more often than a threshold in the training part kept (cell 9:
             0 for collection and genres, 10 for the rest); the first cast member of
             order 0–5 and the first crew member of seven jobs as their own columns
             (cell 11; the author's `category_list == ""` keeps only the first match,
             kept); gaps of release_date, status and runtime filled with the training
             mode, of belongs_to_collection with "none" (cell 13; the column never has a
             gap after cell 8, kept); date, budget in millions, counts of words and
             names, homepage flags and parts, collection flags and the number of the film
             within its collection (cell 15); label codes of the text columns fitted on
             the training part, unseen values as an "unknown" code past the last
             (cell 17); unused columns dropped (cell 19); term frequencies of genres,
             countries, companies, keywords, cast and crew (TfidfVectorizer, use_idf
             False) fitted on the training part, appended in the author's column order
             (cell 21).
  model    — LGBMRegressor (objective regression, metric rmse, learning rate
             0.0132, 32 leaves, min_data_in_leaf 1, feature_fraction 0.609,
             lambda_l1 0.039, lambda_l2 26.68, 592 trees, early_stopping_round 50; the
             DART parameters drop_rate and max_drop are passed and unused under gbdt;
             cell 30), fitted on all training rows with log1p revenue (cell 23) and
             watched on the author's 80/20 split of them (train_test_split, random_state
             1, cell 25) — both watched parts are fitted rows, so the stopping never
             fires. Predictions are expm1 of the model's output (cell 31).

The model's only random step is the column sample of feature_fraction. The author sets
no seed, so LightGBM draws it with its default feature_fraction_seed, 2; the run's model
seed is that feature_fraction_seed here, and the author's model is model seed 2.

Behaviour on today's libraries (20.10/7), the same as the E71 check gives the original:
term frequencies are a dense frame (pd.SparseDataFrame and SparseSeries are gone from
pandas; the author's sparse frame holds the same values, zeros included);
get_feature_names → get_feature_names_out.

Not carried over: listing of ../input and gap counts (cells 1, 3, 4), the preliminary
fit on the 80 % part that chose the 592 trees (cell 27), feature importance and its
plot (cells 28–29), the submission file (cell 31).

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric the
competition's RMSLE of revenue; the notebook prints only LightGBM's training log.
Predictions are revenue.

Data: the competition's training frame as check-data built it (E65), cached as
<data_dir>/frame.parquet on first load.
"""

import ast
import os
import re
from collections import Counter
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import mean_squared_log_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "gravix/gradient-in-a-box"
COMPETITION = "tmdb-box-office-prediction"
TASK = "regression"
TARGET = "revenue"
METRIC = "rmsle"
MSS_COLUMNS = ("production_companies", "cast", "budget")  # 20.10/4
# The booster is built in fit, out of mpfi's reach; these are its own settings.
MODEL_PARAMS = ("num_leaves", "min_data_in_leaf")
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))

DICT_COLUMNS = ['belongs_to_collection', 'genres', 'production_companies',
                'production_countries', 'spoken_languages', 'Keywords', 'cast', 'crew']
TARGET_FIELDS = {'belongs_to_collection': 'name', 'genres': 'name',
                 'production_countries': 'iso_3166_1', 'production_companies': 'name',
                 'spoken_languages': 'iso_639_1', 'Keywords': 'name', 'cast': 'name',
                 'crew': 'name'}
THRESHOLDS = {'belongs_to_collection': 0, 'genres': 0,
              'production_countries': 10, 'production_companies': 10,
              'spoken_languages': 10, 'Keywords': 10, 'cast': 10, 'crew': 10}
ROLE_FIELDS = {'cast_copy': {'field': 'name', 'role_field': 'order', 'role_values': [0, 1, 2, 3, 4, 5]},
               'crew_copy': {'field': 'name', 'role_field': 'job',
                             'role_values': ['Director', 'Producer',
                                             'Executive Producer', 'Writer', 'First Assistant Director',
                                             'Associate Producer', 'Director of Photography']}}
FILLNA_COLUMNS = {'release_date': 'mode', 'status': 'mode', 'belongs_to_collection': 'none',
                  'runtime': 'mode'}
CATEGORIZED = ['belongs_to_collection', 'status', 'original_language', 'homepage_base',
               'homepage_extension']
REMOVED = ['id', 'homepage', 'imdb_id', 'original_title', 'spoken_languages', 'overview',
           'poster_path', 'tagline', 'title', 'release_date', 'crew_copy', 'cast_copy']
VECTORIZED = ['genres', 'production_countries', 'production_companies', 'Keywords', 'cast', 'crew']
# Cell 30; feature_fraction's seed is the model seed (see the docstring).
LGB_PARAMS = {'drop_rate': 0.09777484320779173, 'feature_fraction': 0.6087324102659581,
              'lambda_l1': 0.03915143495854047, 'lambda_l2': 26.68081917087524,
              'learning_rate': 0.013231541159028165, 'max_drop': 67}


def text_to_dict(df: pd.DataFrame) -> pd.DataFrame:
    for column in DICT_COLUMNS:
        df[column] = df[column].apply(lambda x: {} if pd.isna(x) else ast.literal_eval(x))
    return df


def build_category_list(x: Any, field: str, feature: str) -> str:
    regex = re.compile('[^0-9a-zA-Z_]')
    category_list = ""
    for d in x:
        new_category = regex.sub('', d[field].lower().replace(" ", "_"))
        category_list += " " + new_category
    return category_list.strip()


def streamline(x: str, kept: list[str]) -> str:
    streamlined = ""
    for w in x.split(" "):
        if w in kept:
            streamlined = streamlined + " " + w
    return streamlined.strip()


def build_category_list_with_roles(x: Any, v: dict[str, Any], rv: Any) -> str:
    regex = re.compile('[^0-9a-zA-Z_]')
    category_list = ""
    for d in x:
        if d[v['role_field']] != rv:
            pass
        else:
            if category_list == "":
                new_category = regex.sub('', d[v['field']].lower().replace(" ", "_"))
                category_list += " " + new_category
    return category_list.strip()


def extract_nb_within_collection(r: pd.Series) -> Any:
    regex = re.compile('[^0-9a-zA-Z_]')
    original_title = regex.sub('', r['original_title'].lower().replace(" ", "_"))
    if r['is_part_of_collection'] == 0:
        return 0
    else:
        if (r['belongs_to_collection'] == original_title + '_collection') or (r['belongs_to_collection'] == original_title):
            return 1
        else:
            regex = re.compile('[^0-9]')
            probable_number = regex.sub('', r['original_title'])
            if probable_number == '' or int(probable_number) > 5:
                return 0
            else:
                return probable_number


def feature_addition(df: pd.DataFrame) -> pd.DataFrame:
    df['release_year'] = df.release_date.apply(lambda x: x[-2:]).astype('int')
    df['release_month'] = df.release_date.apply(lambda x: x.split('/')[0]).astype('int')
    df['release_quarter'] = df.release_month % 4 + 1
    df['budget'] = df.budget / 1000000
    df['nb_spoken_languages'] = df.spoken_languages.apply(lambda r: len(r.split(' ')))
    df['nb_words_overview'] = df.overview.apply(lambda x: len(str(x).split(' ')))
    df['nb_production_companies'] = df.production_companies.apply(lambda x: len(x.split(' ')))
    df['nb_production_countries'] = df.production_countries.apply(lambda x: len(x.split(' ')))
    df['nb_cast'] = df.cast.apply(lambda x: len(x.split(' ')))
    df['nb_crew'] = df.crew.apply(lambda x: len(x.split(' ')))
    df['nb_keywords'] = df.Keywords.apply(lambda x: len(x.split(' ')))
    df['nb_words_title'] = df.title.apply(lambda x: len(str(x).split(' ')))
    df['nb_words_tagline'] = df.tagline.apply(lambda x: len(str(x).split(' ')))
    df['nb_words_original_title'] = df.original_title.apply(lambda x: len(x.split(' ')))
    df['has_original_title'] = (df.title == df.original_title).astype('int')
    df['has_homepage'] = 1 - df.homepage.isna().astype('int')
    df['homepage_base'] = df.homepage.apply(lambda x: str(x).split('//')[-1].split('/')[0].split('www.')[-1].split('.')[0])
    df['homepage_extension'] = df.homepage.apply(lambda x: str(x).split('//')[-1].split('/')[0].split('www.')[-1].split('.')[-1]).fillna(value='')
    df['is_part_of_collection'] = 1 - (df.belongs_to_collection == '').astype('int')
    df['nb_within_collection'] = df.apply(lambda r: extract_nb_within_collection(r), axis=1).astype('int')
    return df


class AuthorFeatures(BaseEstimator, TransformerMixin):
    """Cells 6–21: what the author fits on train is fitted on the rows given to fit."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorFeatures":
        self._prepare(X, fitting=True)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return self._prepare(X, fitting=False)

    def fit_transform(self, X: pd.DataFrame, y: Any = None, **fit_params: Any) -> pd.DataFrame:
        return self._prepare(X, fitting=True)

    def _prepare(self, X: pd.DataFrame, fitting: bool) -> pd.DataFrame:
        df = text_to_dict(X.reset_index(drop=True).copy())
        df['crew_copy'] = df['crew']
        df['cast_copy'] = df['cast']
        for k, v in TARGET_FIELDS.items():
            df[k] = df[k].apply(lambda x: build_category_list(x, v, k))
        if fitting:
            self.kept_ = {}
            for k, v in THRESHOLDS.items():
                c = Counter(" ".join(df[k]).split(" "))
                self.kept_[k] = [w for w, nb in c.items() if nb > v]
        for k in THRESHOLDS:
            df[k] = df[k].apply(lambda x: streamline(x, self.kept_[k]))
        role_columns = []
        for k, v in ROLE_FIELDS.items():
            for rv in v['role_values']:
                striped_rv = str(rv).lower().replace(' ', '_')
                role_columns.append(k + '_' + striped_rv)
                df[k + '_' + striped_rv] = df[k].apply(lambda x: build_category_list_with_roles(x, v, rv))
        if fitting:
            self.fills_ = {k: df[k].mode()[0] if v == 'mode' else v for k, v in FILLNA_COLUMNS.items()}
        for k, fill in self.fills_.items():
            df[k] = df[k].fillna(value=fill)
        df = feature_addition(df)
        if fitting:
            self.encoders_ = {}
            for c in CATEGORIZED + role_columns:
                le = LabelEncoder()
                le.fit_transform(df[c])
                le.classes_ = np.append(le.classes_, 'unknown')
                self.encoders_[c] = le
        for c, le in self.encoders_.items():
            if not fitting:
                # Cell 17 tests membership before 'unknown' is appended to the classes.
                df[c] = df[c].map(lambda s: 'unknown' if s not in le.classes_[:-1] else s)
            df[c] = le.transform(df[c])
        df = df.drop(REMOVED, axis=1)
        if fitting:
            self.vectorizers_ = {f: TfidfVectorizer(use_idf=False).fit(df[f]) for f in VECTORIZED}
        for f in VECTORIZED:
            vectorizer = self.vectorizers_[f]
            names = [f + '_' + v for v in vectorizer.get_feature_names_out()]
            tf = pd.DataFrame(vectorizer.transform(df[f]).toarray(), columns=names)
            df = pd.concat([df, tf], axis=1).drop(f, axis=1)
        return df


class AuthorLGBM(RegressorMixin, BaseEstimator):
    """Cells 25 and 30: LightGBM on every row given, watched on the author's 80/20 split of them."""

    def __init__(self, num_leaves: int = 32, min_data_in_leaf: int = 1, num_trees: int = 592,
                 early_stopping_round: int = 50, valid_seed: int = 1, random_state: int = 2) -> None:
        self.num_leaves = num_leaves
        self.min_data_in_leaf = min_data_in_leaf
        self.num_trees = num_trees
        self.early_stopping_round = early_stopping_round
        self.valid_seed = valid_seed
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y: Any) -> "AuthorLGBM":
        y = pd.Series(np.asarray(y, dtype=float))
        x_train, x_validate, y_train, y_validate = train_test_split(
            X, y, test_size=0.2, random_state=self.valid_seed)
        self.model_ = lgb.LGBMRegressor(
            objective='regression', metric='rmse', early_stopping_round=self.early_stopping_round,
            num_leaves=self.num_leaves, min_data_in_leaf=self.min_data_in_leaf,
            num_trees=self.num_trees, feature_fraction_seed=self.random_state,
            n_jobs=N_JOBS, deterministic=True, verbose=-1, **LGB_PARAMS)
        self.model_.fit(X, y.values, eval_set=[(x_train, y_train), (x_validate, y_validate)])
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.model_.predict(X)


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    return Pipeline([("features", AuthorFeatures()), ("model", AuthorLGBM())])


def rmsle(y: Any, predicted: Any) -> float:
    return float(np.sqrt(mean_squared_log_error(y, np.clip(predicted, 0, None))))


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    train, held = frame.loc[~test], frame.loc[test]
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    pipeline.fit(train.drop(columns=[TARGET]), np.log1p(train[TARGET].to_numpy()))
    predicted = np.expm1(pipeline.predict(held.drop(columns=[TARGET])))
    return RunResult(rmsle(held[TARGET], predicted), held.index.to_numpy(), predicted)
