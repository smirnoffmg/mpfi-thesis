"""CES adapter: Kaggle kernel muonneutrino/nyc-taxis-eda-and-mapping-position-to-borough (E70).

nyc-taxi-trip-duration: the duration of a taxi trip in seconds, scored by RMSLE. The
notebook's submitted model re-expressed as a scikit-learn Pipeline; the notebook is not
executed. Cell numbers are those of nyc-taxis-eda-and-mapping-position-to-borough.ipynb.

  distance — the trip's flat-earth distance in km from pickup and dropoff coordinates
             (cell 36: dlon scaled by the cosine of the mean latitude, dlat, Earth radius
             6371, hypot), and its transforms log(d + 0.01), d², √d, d·√d (cell 40); the
             five columns dist, ldist, d2, d1_2, d3_2 in the author's order are the only
             features (cell 40). Row-wise, nothing is fitted.
  model    — LinearRegression with defaults on log(trip_duration + 1) (cells 40, 43, 45),
             prediction exp(p) − 1 (cell 45). The author's `np.max(x, 0)` on each scalar
             prediction is the scalar itself (a reduction over axis 0 of a 0-d value), so
             predictions are not clipped; the same holds in the E71 run of the original.

Not carried over: the pickup/dropoff maps and the census tract and borough mapping
(cells 3–29, read from the author's dataset muonneutrino/new-york-city-census-data):
the borough codes feed only the decision tree of cells 30–32, scored by 10-fold CV and
never submitted, and `pu_do_code` (cell 36), which the author left out of the linear
model (cell 40, commented loop; markdown of cell 39). No external data reaches the
submitted model. The 10-fold CV of cell 43 only prints scores; the submission is the
refit on all rows (cell 45), which is what the adapter fits. The submission file is not
written. The notebook has no random step that reaches the model (KFold random_state=999
without shuffle is the CV only); the model is deterministic, model_seed changes nothing.

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), RMSLE of the
predicted durations (negative ones clipped to 0 for the metric only, as compare.py does).

Data: the competition's training frame as check-data built it (E65), cached as
<data_dir>/frame.parquet on first load.
"""

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import TransformedTargetRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_log_error
from sklearn.pipeline import Pipeline

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "muonneutrino/nyc-taxis-eda-and-mapping-position-to-borough"
COMPETITION = "nyc-taxi-trip-duration"
TASK = "regression"
TARGET = "trip_duration"
METRIC = "rmsle"
MSS_COLUMNS = ("pickup_longitude", "dropoff_latitude", "pickup_latitude")  # 20.10/4
SPLIT_SEED = kaggle.SPLIT_SEED

FEATURES = ["dist", "ldist", "d2", "d1_2", "d3_2"]
Re = 6371  # Earth radius in km


class TripDistance(BaseEstimator, TransformerMixin):
    """Cells 36 and 40: distance and its four transforms, written as the author wrote them."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "TripDistance":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = pd.DataFrame(index=X.index)
        df['dlon'] = (X.dropoff_longitude-X.pickup_longitude) * np.pi/180 *\
            np.cos((X.dropoff_latitude+X.pickup_latitude) * 0.5 * np.pi/180)
        df['dlat'] = (X.dropoff_latitude-X.pickup_latitude) * np.pi/180
        df['dist'] = Re*np.hypot(df.dlon, df.dlat)
        df['ldist'] = np.log(df.dist + 0.01)
        df['d2'] = df.dist*df.dist
        df['d1_2'] = np.sqrt(df.dist)
        df['d3_2'] = df.dist * df.d1_2
        return df[FEATURES]


def log_duration(y: np.ndarray) -> np.ndarray:
    return np.log(y+1)


def duration(p: np.ndarray) -> np.ndarray:
    return np.exp(p) - 1


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    model = TransformedTargetRegressor(
        regressor=LinearRegression(), func=log_duration, inverse_func=duration, check_inverse=False
    )
    return Pipeline([("distance", TripDistance()), ("model", model)])


def rmsle(y: Any, p: np.ndarray) -> float:
    return float(np.sqrt(mean_squared_log_error(y, np.clip(p, 0, None))))


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    features = frame.drop(columns=[TARGET])
    pipeline.fit(features.loc[~test], frame.loc[~test, TARGET])
    predicted = pipeline.predict(features.loc[test])
    return RunResult(rmsle(frame.loc[test, TARGET], predicted), frame.index[test].to_numpy(), predicted)
