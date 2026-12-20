"""CES adapter: Kaggle kernel aschittko/movie-revenue-prediction (E70, 01.11.2026).

tmdb-box-office-prediction: the box-office revenue of a film. The notebook writes twelve
submissions (cells 104–106) and names none as chosen; by 21.10/1 the last one is carried
over, "GradientBoostRegressor + DecisionTree 10", which is gb_rf_models[9] (cell 105: the
name says decision tree, the model is the gradient boosting on a random forest — kept).
It is re-expressed here as a scikit-learn Pipeline; the notebook is not executed. Cell
numbers are those of movie-revenue-prediction.ipynb.

  features — the author's feature code over every row at once, as the author runs it on
             train and test concatenated (cells 2, 4, 27, 34, 43–50, 55–59, 68, 81): the
             training part first, the holdout after (`first_part` rows).
             collection_iteration_seq is 1 for a film without belongs_to_collection and 0
             for the others (cell 27: the column is inserted at the position equal to the
             label of the first such row; were that past the last column, the author's
             except branch would leave the others NaN — both kept). Cells 29–32, which were
             to number the films of a collection, do nothing: the loop of cell 30 is a
             markdown cell, so collection_ids stays empty. popularity_cast and
             popularity_crew: every person's rating is the mean popularity of the films they
             appear in, over training and holdout rows together, and a film's value is the
             mean rating of its cast (crew), 0 without one (cells 43–50, 55–59, with the
             author's to_json repair of the JSON strings, cell 3; a string it cannot repair
             raises, as in the notebook). The model sees the columns left after the
             drop list of cell 89 in the order of the author's frame; on the shared split
             the first film without a collection is row 2, so: popularity_crew,
             collection_iteration_seq, popularity_cast, budget, popularity, runtime.
  rows     — training rows with a gap in these columns are dropped (cell 89, X.dropna; two
             films without runtime in the competition's train).
  impute   — gaps of runtime in the rows predicted are filled by IterativeImputer
             (random_state 42) fitted on the complete rows of the same part, the value
             taken from the sixth output column (cell 106); the imputer drops the empty
             revenue column of the author's df_submit by itself, so it is left out here.
  model    — GradientBoostingRegressor with defaults whose init is
             RandomForestRegressor(max_depth=10) (cells 89, 100); the boosting refits its
             init on the same rows, so the forest fitted in cell 89 is replaced. Fitted on
             raw revenue (cell 89).

The author seeds nothing: the forests, the boosting and train_test_split draw from numpy's
global generator. Here the run's model seed is the random_state of the forest and of the
boosting.

Behaviour on today's libraries (20.10/7), the same as the E71 check gives the original:
the per-person ratings are floats from the start (cells 43, 55 build them as int 0 and add
float popularity with .at; pandas 1.5–2.x upcast the column, pandas 3 refuses, pandas
before 1.5 truncated silently — the float reading is the one carried over).

Not carried over: info/describe printouts, missingno matrices, plotly and matplotlib
plots (cells 8–39, 47–48, 51–52, 58, 60, 66–67, 69–72, 82–84), has_homepage (cell 65; the
drop list of cell 89 removes it before the model), the other eleven submissions and the
models only they use (cells 86, 91–98, 102: linear regression, decision trees, AdaBoost),
the forests other than max_depth 10 and the boostings on them (cells 89, 100), the
train scores and their plots, the unused train_test_split of cells 86–102 (its test part
is never read), pip install pydotplus (cell 87), the submission files and zip (cells
104–107).

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric the
competition's RMSLE of revenue, negative predictions clipped at 0 for the logarithm; the
notebook prints only R² on its own training rows. Predictions are revenue.

Data: the competition's training frame as check-data built it (E65), cached as
<data_dir>/frame.parquet on first load.
"""

import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer
from sklearn.metrics import mean_squared_log_error
from sklearn.pipeline import Pipeline

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "aschittko/movie-revenue-prediction"
COMPETITION = "tmdb-box-office-prediction"
TASK = "regression"
TARGET = "revenue"
METRIC = "rmsle"
MSS_COLUMNS = ("production_companies", "cast", "budget")  # 20.10/4
SPLIT_SEED = kaggle.SPLIT_SEED

DROPPED = ['single', 'has_homepage', 'cast_json', 'crew_json', 'crew', 'cast', 'Keywords', 'title',
           'tagline', 'status', 'spoken_languages', 'release_date', 'production_companies',
           'production_countries', 'poster_path', 'overview', 'original_title', 'original_language',
           'imdb_id', 'genres', 'id', 'index']


def repl_quotes(m: re.Match[str]) -> str:
    preq = m.group(1)
    qbody = m.group(2)
    qbody = re.sub(r'"', r"'", qbody)
    return preq + '"' + qbody + '"'


def to_json(s: str) -> tuple[Any, str]:
    safe = s.replace("'", '"')
    safe = re.sub(r'("[\s\w]*)"([\s\w]*")', r"\1'\2", safe)
    safe = re.sub(r'([:\[,{]\s*)"(.*?)"(?=\s*[:,\]}])', repl_quotes, safe)
    safe = safe.replace("None", 'null')
    safe = safe.replace("\\'", "'")
    safe = safe.replace("\\x92", "'")
    safe = safe.replace("\\xa0", "-")
    safe = safe.replace("\\xad", "-")
    try:
        cast_json = json.loads(safe)
    except:  # noqa: E722 — the author's bare except; the return below then raises
        pass
    return cast_json, safe  # noqa: F821 — unbound when json.loads failed, as in cell 3


def _people_popularity(df: pd.DataFrame, column: str) -> list[float]:
    """Cells 43–50 (cast) and 55–59 (crew): mean film popularity per person, then per film."""
    films: list[list[str] | None] = []
    for value in df[column]:
        if str(value) == "nan":
            films.append(None)
            continue
        people, _ = to_json(value)
        films.append([p['name'] for p in people])
    total: dict[str, float] = {}
    count: dict[str, int] = {}
    for names in films:
        for name in names or []:
            total.setdefault(name, 0)
            count.setdefault(name, 0)
    for names, popularity in zip(films, df['popularity']):
        for name in names or []:
            total[name] += popularity
            count[name] += 1
    rating = {}
    for name in total:
        try:
            rating[name] = total[name] / count[name]
        except ZeroDivisionError:
            rating[name] = 0
    out = []
    for names in films:
        if names is None:
            out.append(0.0)
            continue
        value = 0
        n = 0
        for name in names:
            value += rating[name]
            n += 1
        try:
            out.append(value / n)
        except ZeroDivisionError:
            out.append(0)
    return out


class AuthorFeatures(BaseEstimator, TransformerMixin):
    """Cells 2–81 over every row; returns the model columns of cell 89 in the author's order."""

    def __init__(self, first_part: int = 0) -> None:
        self.first_part = first_part

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorFeatures":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df_all = X.reset_index(drop=True)
        df_all.reset_index(inplace=True)
        # The author's frame carries revenue here (NaN on test rows); it sets where cell 27 can insert.
        df_all[TARGET] = np.nan
        df_all['cast_json'] = ""
        df_all['crew_json'] = ""
        df_all.insert(0, 'popularity_cast', np.float64(0))
        df_all.insert(0, 'popularity_crew', np.float64(0))
        df_all.insert(0, 'has_homepage', 0)
        singles = df_all['belongs_to_collection'].isna().to_numpy()
        first = int(np.flatnonzero(singles)[0])
        if first <= df_all.shape[1]:
            df_all.insert(first, "collection_iteration_seq", 0)
            df_all.insert(first, "single", 0)
            df_all.loc[singles, ['collection_iteration_seq', 'single']] = 1
        else:
            df_all['collection_iteration_seq'] = np.where(singles, 1.0, np.nan)
            df_all['single'] = np.where(singles, 1.0, np.nan)
        df_all.drop(labels=['belongs_to_collection'], axis=1, inplace=True)
        df_all['popularity_cast'] = _people_popularity(df_all, 'cast')
        df_all['popularity_crew'] = _people_popularity(df_all, 'crew')
        df_all.drop(labels=['homepage'], axis=1, inplace=True)
        return df_all.drop(columns=[c for c in DROPPED + [TARGET] if c in df_all.columns])


class RuntimeImputer(BaseEstimator, TransformerMixin):
    """Cell 106: runtime gaps of the rows predicted, from IterativeImputer on their complete rows."""

    def __init__(self, imputer_seed: int = 42) -> None:
        self.imputer_seed = imputer_seed

    def fit(self, X: pd.DataFrame, y: Any = None) -> "RuntimeImputer":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df_submit = X.copy()
        missing = df_submit['runtime'].isna()
        if not missing.any():
            return df_submit
        runtime_imputer = IterativeImputer(random_state=self.imputer_seed)
        runtime_imputer.fit(df_submit[~missing])
        runtimes = runtime_imputer.transform(df_submit[missing])
        df_submit.loc[missing, 'runtime'] = runtimes[:, 5]
        return df_submit


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    model = GradientBoostingRegressor(init=RandomForestRegressor(max_depth=10))
    return Pipeline([("features", AuthorFeatures()), ("impute", RuntimeImputer()),
                     ("model", model)])


def rmsle(y: Any, predicted: Any) -> float:
    return float(np.sqrt(mean_squared_log_error(y, np.clip(predicted, 0, None))))


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    train, held = frame.loc[~test], frame.loc[test]
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    if "features" in pipeline.named_steps:
        pipeline.set_params(features__first_part=len(train))
    prepare, rest = pipeline[:1], pipeline[1:]
    features = prepare.fit_transform(pd.concat([train, held]).drop(columns=[TARGET]))
    fit_rows, held_rows = features.iloc[:len(train)], features.iloc[len(train):]
    keep = fit_rows.notna().all(axis=1).to_numpy()
    rest.fit(fit_rows[keep], train[TARGET].to_numpy()[keep])
    predicted = rest.predict(held_rows)
    return RunResult(rmsle(held[TARGET], predicted), held.index.to_numpy(), predicted)
