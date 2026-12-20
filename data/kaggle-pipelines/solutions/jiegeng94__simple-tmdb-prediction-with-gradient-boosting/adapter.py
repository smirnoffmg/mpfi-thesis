"""CES adapter: Kaggle kernel jiegeng94/simple-tmdb-prediction-with-gradient-boosting (E70).

tmdb-box-office-prediction: a film's box office revenue. The notebook's last submission
re-expressed as a scikit-learn Pipeline; the notebook is not executed. Cell numbers are
those of simple-tmdb-prediction-with-gradient-boosting.ipynb.

  features — the author's feature code for the nine columns of the last submission:
             genres parsed from the JSON text by eval, '' when that raises (cell 7);
             tagline_len (cell 11); runtime gaps as 0 (cell 15); gaps in the holdout's
             release_date filled with the holdout's own mode, training gaps left (cell 19);
             release_year from pd.to_datetime, years above 2020 less 100 (cell 24); genre
             dummies, the genre list from the training part, str.contains on either part
             (cell 26); log1p(budget) (cell 69); the list sfs_fatures (cell 89).
  model    — GradientBoostingRegressor(criterion friedman_mse, max_depth 5, max_features
             sqrt, min_samples_leaf 4, min_samples_split 3, 110 trees; cell 89) on
             log1p(revenue) (cell 69), predictions back through expm1 (cell 89).

The author's random_state=1 is replaced by the run's seed; compare.py runs seed 1. The last
of the two submissions is carried over (21.10/1). criterion='friedman_mse' stays as written:
scikit-learn 1.9.1 warns that it has no effect and splits on squared_error (20.10/7).

production_companies and cast, two of the three MSS columns, feed only company_count and
total_staff, which cell 89's list omits, so nothing here reads them. log1p of a budget below
-1 is NaN, which the model refuses: gaussian noise on budget raises at every dose.

Not transferred, nothing of it reaches the last submission: EDA and plots (cells 5, 9,
13, 22, 36-49); the other feature columns (cells 7, 11, 28-34: production companies and
countries, language, cast, crew); the feature selections, the first submission and its
accuracy loop (cells 53-65, 73-77); select_model and fill_budget, defined and never
called (cells 71, 80), with the commented-out calls (cells 82, 84); the SFS run (cell
88), whose chosen list the author typed into cell 89.

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric RMSLE
on the raw revenue, predictions are the revenue the author submits.

Data: the competition's training frame as check-data built it (E65), cached as
<data_dir>/frame.parquet on first load.
"""

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_squared_log_error
from sklearn.pipeline import Pipeline

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "jiegeng94/simple-tmdb-prediction-with-gradient-boosting"
COMPETITION = "tmdb-box-office-prediction"
TASK = "regression"
TARGET = "revenue"
METRIC = "rmsle"
MSS_COLUMNS = ("production_companies", "cast", "budget")  # 20.10/4
SPLIT_SEED = kaggle.SPLIT_SEED

SFS_FEATURES = ['budget', 'popularity', 'runtime', 'tagline_len', 'release_year', 'genre_Drama',
                'genre_Family', 'genre_Thriller', 'genre_Crime']


def _proc_json(string: Any, key: str) -> str:
    try:
        data = eval(string)
        return ",".join([d[key] for d in data])
    except:  # noqa: E722
        return ''


def _genre_list(names: pd.Series) -> list[str]:
    genres: list[str] = []
    for val in names:
        for gen in val.split(','):
            if gen != '' and gen not in genres:
                genres.append(gen)
    return genres


class AuthorFeatures(BaseEstimator, TransformerMixin):
    """Cells 7-69 for the columns of cell 89; the holdout gets the author's test-only fills."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorFeatures":
        self.genres_ = _genre_list(X['genres'].apply(lambda x: _proc_json(x, 'name')))
        return self

    def _features(self, X: pd.DataFrame, holdout: bool) -> pd.DataFrame:
        df = X.copy()
        df['genres'] = df['genres'].apply(lambda x: _proc_json(x, 'name'))
        df['tagline_len'] = df['tagline'].apply(lambda x: 0 if x is np.nan else len(x))
        df['runtime'] = df['runtime'].fillna(0)
        if holdout:
            df.loc[df['release_date'].isnull(), 'release_date'] = df['release_date'].mode()[0]
        release_date = pd.to_datetime(df['release_date'])
        df['release_year'] = release_date.dt.year
        df['release_year'] = df['release_year'].apply(lambda x: x - 100 if x > 2020 else x)
        for gen in self.genres_:
            df['genre_' + gen.replace(' ', '_')] = df['genres'].str.contains(gen).astype('uint8')
        df['budget'] = np.log1p(df['budget'])
        return df[SFS_FEATURES]

    def fit_transform(self, X: pd.DataFrame, y: Any = None, **fit_params: Any) -> pd.DataFrame:
        return self.fit(X)._features(X, holdout=False)

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return self._features(X, holdout=True)


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    return Pipeline([
        ("features", AuthorFeatures()),
        ("model", GradientBoostingRegressor(criterion='friedman_mse', max_depth=5, max_features='sqrt',
                                            min_samples_leaf=4, min_samples_split=3, n_estimators=110,
                                            random_state=1)),
    ])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    features = frame.drop(columns=[TARGET])
    pipeline.fit(features.loc[~test], np.log1p(frame.loc[~test, TARGET]))
    predicted = np.expm1(pipeline.predict(features.loc[test]))
    truth = frame.loc[test, TARGET]
    metric = np.sqrt(mean_squared_log_error(truth, np.clip(predicted, 0, None)))
    return RunResult(float(metric), frame.index[test].to_numpy(), predicted)
