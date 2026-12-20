"""CES adapter: Kaggle kernel akkibansal/box-office-prediction (E70, 04.11.2026).

tmdb-box-office-prediction: a film's box-office revenue, scored by RMSLE. The notebook's
last submission re-expressed as a scikit-learn Pipeline; the notebook is not executed.
Cell numbers are those of box-office-prediction.ipynb.

  features — the author's feature code, kept as written (cells 4–56): imdb_id and
             poster_path dropped (cell 4); 0/1 flags for homepage (5–6) and collection
             (7–8); counts of the list-valued columns genres (10, 12–13),
             production_companies (14, 16, 18), production_countries (19, 21–22), cast
             (25, 27–28), crew (29, 31–32), Keywords (45, 47–48) and spoken_languages
             (52–53), each eval'd, 0 when missing; overview, original_title, status,
             title and tagline dropped, a tagline flag kept (23–24, 33, 44, 48–50);
             original_language as 1 for en, 2 for zh, 0 otherwise (35); runtime gaps
             filled with the mean of the rows at hand (51); budget as log1p (56);
             columns in the author's order without id (59, 65).
             release_day (cells 38, 40–42): cell 38 sets the test's release_date from
             the TRAINING frame (`test['release_date']=pd.to_datetime(data['release_date'])`),
             so pandas aligns by index and holdout row i gets the weekday of training row
             i; rows past the training length would be NaN, filled with 0 (cell 41). Kept
             as written: fit stores the training weekdays by position and transform
             hands them out by position, which for the training rows is their own day.
  model    — GradientBoostingRegressor with defaults (cell 80) fitted on log1p(revenue)
             (cell 59) of the 80 % of the training rows that train_test_split(test_size=0.2)
             leaves (cell 70; the author's split is unseeded, here seeded with the model
             seed, 01.11 a); GradientBoostingRegressor() gets the model seed too.
             Predictions back through expm1 (cell 81).

21.10/1: the notebook writes four submissions (random forest, cell 67; LightGBM, cell 74;
XGBoost, cell 79; GradientBoosting, cell 81) and names none as chosen; the last one is
carried over. Not transferred: EDA and plots (cells 2–3, 9, 11, 15, 17, 20, 26, 30, 34,
36–37, 39, 43, 46, 54–55, 72), the cross-validation printouts of LinearRegression and the
random forest (61, 63), the earlier submissions (66–67, 69–79), the submission file.

The test's runtime gaps are filled with the test's own mean (cell 51), the training
part's with its own; the transform fills whatever rows it is given with their mean.

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
RMSLE on revenue; predictions are revenue.

Data: the competition's training frame as check-data built it (E65), cached as
<data_dir>/frame.parquet on first load.
"""

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_squared_log_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "akkibansal/box-office-prediction"
COMPETITION = "tmdb-box-office-prediction"
TASK = "regression"
TARGET = "revenue"
METRIC = "rmsle"
MSS_COLUMNS = ("production_companies", "cast", "budget")  # 20.10/4
# The booster is built inside the wrapper's fit; mpfi moves these by name (PPS).
MODEL_PARAMS = ("n_estimators", "max_depth", "learning_rate")
SPLIT_SEED = kaggle.SPLIT_SEED

COUNTED = (
    ("genres", "num_genres"),
    ("production_companies", "num_prod_companies"),
    ("production_countries", "num_prod_countries"),
    ("cast", "cast_count"),
    ("crew", "crew_count"),
    ("Keywords", "Keywords_count"),
    ("spoken_languages", "spoken_count"),
)
# The column order of the author's frame after cells 4–56 (cells 59, 65).
COLUMNS = (
    "budget", "original_language", "popularity", "runtime", "has_homepage", "collection",
    "num_genres", "num_prod_companies", "num_prod_countries", "cast_count", "crew_count",
    "release_day", "Keywords_count", "isTaglineNA", "spoken_count",
)


def _count(values: pd.Series) -> list[int]:
    return [0 if pd.isnull(v) else len(eval(v)) for v in values]


class AuthorFeatures(BaseEstimator, TransformerMixin):
    """Cells 4–56; release_day by position from the training rows, as cell 38 does."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorFeatures":
        self.release_days_ = pd.to_datetime(X["release_date"]).dt.dayofweek.to_numpy()
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = pd.DataFrame(index=X.index)
        out["budget"] = np.log1p(X["budget"])
        out["original_language"] = X["original_language"].apply(
            lambda x: 1 if x == 'en' else (2 if x == 'zh' else 0))
        out["popularity"] = X["popularity"]
        out["runtime"] = X["runtime"].fillna(X["runtime"].mean())
        out["has_homepage"] = X["homepage"].notna().astype(int)
        out["collection"] = X["belongs_to_collection"].notna().astype(int)
        for column, name in COUNTED:
            out[name] = _count(X[column])
        days = np.zeros(len(X))
        shared = min(len(X), len(self.release_days_))
        days[:shared] = self.release_days_[:shared]
        out["release_day"] = days
        out["isTaglineNA"] = X["tagline"].notna().astype(int)
        return out[list(COLUMNS)]


class SplitGradientBoosting(RegressorMixin, BaseEstimator):
    """Cells 59, 70, 80–81: boosting on log1p(revenue) of an 80 % split of the rows given."""

    def __init__(self, n_estimators: int = 100, max_depth: int = 3, learning_rate: float = 0.1,
                 random_state: int = 0) -> None:
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.random_state = random_state

    def fit(self, X: Any, y: Any) -> "SplitGradientBoosting":
        X_train, _, y_train, _ = train_test_split(
            np.asarray(X, dtype=float), np.log1p(np.asarray(y)), test_size=0.2,
            random_state=self.random_state,
        )
        self.model_ = GradientBoostingRegressor(
            n_estimators=self.n_estimators, max_depth=self.max_depth,
            learning_rate=self.learning_rate, random_state=self.random_state,
        ).fit(X_train, y_train)
        return self

    def predict(self, X: Any) -> np.ndarray:
        return np.expm1(self.model_.predict(np.asarray(X, dtype=float)))


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    return Pipeline([("features", AuthorFeatures()), ("model", SplitGradientBoosting())])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    features = frame.drop(columns=[TARGET])
    pipeline.fit(features.loc[~test], frame.loc[~test, TARGET])
    predicted = pipeline.predict(features.loc[test])
    metric = np.sqrt(mean_squared_log_error(frame.loc[test, TARGET], np.clip(predicted, 0, None)))
    return RunResult(float(metric), frame.index[test].to_numpy(), predicted)
