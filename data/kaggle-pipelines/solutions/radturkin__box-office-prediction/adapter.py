"""CES adapter: Kaggle kernel radturkin/box-office-prediction (E70, 03.11.2026).

tmdb-box-office-prediction: the box-office revenue of a film. The notebook's one
submission (cell 43: `lr`, a LinearRegression fitted on the whole train in cell 37)
re-expressed as a scikit-learn Pipeline; the notebook is not executed. Cell numbers are
those of box-office-prediction.ipynb.

  runtime  — the author types in the runtimes of the six films without one, by row
             position of Kaggle's train (1335, 2302) and test (243, 1489, 1632, 3817)
             (cell 17). Here they are set by film id (ids 1336, 2303 of train; 3244, 4490,
             4633, 6818 of test), the same films: on the shared split the positions name
             other films, and LinearRegression refuses the gaps left (both films without
             runtime are in the competition's train: id 2303 falls in the training part,
             id 1336 in the holdout). The same patch goes into the original (decision 02.11
             (e), patches.md); the four test ids never occur in our frame.
  features — cells 4–15, 23, 25, 29: month and year as the strings before the first and
             after the last "/" of release_date (gaps filled "0/0", cell 4 — the author
             fills test only; the competition's train has none), homepage as 0/1,
             collection_name as the name of the first dict of belongs_to_collection
             ("None" without one) and has_collection, status as notnull (always 1). The
             model sees, in the author's order, budget, homepage, popularity, runtime,
             status, has_collection (passed as they are) and the one-hot columns of
             original_language, month, year, collection_name.
  encode   — OneHotEncoder(sparse_output=False, handle_unknown='ignore') fitted on the
             training part (cell 28), unseen values all zeros.
  model    — LinearRegression with defaults on raw revenue (cell 37), predicting the
             holdout (cell 43).

Not carried over: the genre and language lists (cells 10, 13; cell 23 drops them before
the model), the plots (cells 19–21), the printouts (cells 29, 34), the unseeded
train_test_split of cell 33 and the scores on its part (cells 37–39; the submission model
is fitted on all rows), the MinMaxScaler pipelines with LinearRegression and Lasso
(cells 36, 39–41; no submission uses them), the submission file (cells 42–43).

LinearRegression draws nothing at random: the model seed changes no prediction.

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric the
competition's RMSLE of revenue, negative predictions clipped at 0 for the logarithm; the
notebook prints RMSE and R² on rows it also trained on. Predictions are revenue.

Data: the competition's training frame as check-data built it (E65), cached as
<data_dir>/frame.parquet on first load.
"""

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_log_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "radturkin/box-office-prediction"
COMPETITION = "tmdb-box-office-prediction"
TASK = "regression"
TARGET = "revenue"
METRIC = "rmsle"
MSS_COLUMNS = ("production_companies", "cast", "budget")  # 20.10/4
SPLIT_SEED = kaggle.SPLIT_SEED

# Cell 17, by film id instead of Kaggle's row position.
RUNTIMES = {2303: 86, 1336: 130, 3244: 93, 4490: 91, 4633: 100, 6818: 90}
OHE_COLS = ['original_language', 'month', 'year', 'collection_name']
NON_OHE_COLS = ['budget', 'homepage', 'popularity', 'runtime', 'status', 'has_collection']


class AuthorFeatures(BaseEstimator, TransformerMixin):
    """Cells 4–17 and 23: the columns the model sees, before one-hot encoding."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorFeatures":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()
        df['release_date'] = df['release_date'].fillna("0/0")
        df['month'] = df['release_date'].apply(lambda x: x.split("/")[0])
        df['year'] = df['release_date'].apply(lambda x: x.split("/")[-1])
        df['homepage'] = df['homepage'].notnull().astype(int)
        df['belongs_to_collection'] = df['belongs_to_collection'].fillna('None')
        named = ~(df['belongs_to_collection'] == 'None')
        df['collection_name'] = df[named]['belongs_to_collection'].apply(lambda x: eval(x)[0]['name'])
        df.loc[~named, 'collection_name'] = 'None'
        df['has_collection'] = 0
        df.loc[~(df['collection_name'] == 'None'), 'has_collection'] = 1
        df['status'] = df['status'].notnull().astype(int)
        fill = df['id'].map(RUNTIMES)
        df['runtime'] = df['runtime'].where(fill.isna(), fill)
        return df[NON_OHE_COLS + OHE_COLS]


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    encode = ColumnTransformer([
        ("keep", "passthrough", NON_OHE_COLS),
        ("ohe", OneHotEncoder(sparse_output=False, handle_unknown='ignore'), OHE_COLS),
    ])
    return Pipeline([("features", AuthorFeatures()), ("encode", encode),
                     ("model", LinearRegression())])


def rmsle(y: Any, predicted: Any) -> float:
    return float(np.sqrt(mean_squared_log_error(y, np.clip(predicted, 0, None))))


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    features = frame.drop(columns=[TARGET])
    pipeline.fit(features.loc[~test], frame.loc[~test, TARGET])
    predicted = pipeline.predict(features.loc[test])
    return RunResult(rmsle(frame.loc[test, TARGET], predicted), frame.index[test].to_numpy(), predicted)
