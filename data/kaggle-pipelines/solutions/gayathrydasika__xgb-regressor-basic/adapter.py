"""CES adapter: Kaggle kernel gayathrydasika/xgb-regressor-basic (E70, 05.11.2026).

mercedes-benz-greener-manufacturing: the time a car spends on the test bench. The
notebook's model re-expressed as a scikit-learn Pipeline; the notebook is not executed.
Cell numbers are those of xgb-regressor-basic.ipynb.

  encode — every text column label encoded by a LabelEncoder fitted on the rows it is
           given (cells 4 and 7): the training part on its own values when fitting, the
           holdout on its own values when predicting, so the same code can name
           different categories in the two parts (the author encodes train and test
           apart) — kept. ID is dropped (cells 5, 7).
  model  — XGBRegressor with the library's defaults (cell 6), fitted on the encoded
           training matrix; before predicting, gaps of the test matrix are filled with
           -999 (cell 7; the training matrix is not filled).

The author sets no seed; xgboost's default seed (0) is replaced by the run's seed. With
the default settings (no row or column subsampling) the seed changes nothing.

Not carried over: the input listing (cell 0), the printed model (cell 6) and the head of
the submission frame (cell 8); the submission file is not written, as in the notebook,
where its to_csv is commented out (cell 8). xgboost 3.4.1 takes the test matrix as X:
the author's predict(data=...) is the old keyword name (20.10/7).

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric R²
(the competition's), predictions are times.
"""

import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin
from sklearn.metrics import r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "gayathrydasika/xgb-regressor-basic"
COMPETITION = "mercedes-benz-greener-manufacturing"
TASK = "regression"
TARGET = "y"
METRIC = "r2"
MSS_COLUMNS = ("X0", "X127", "X314")  # 20.10/4
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))


def _is_text(column: pd.Series) -> bool:
    return column.dtype == "object" or pd.api.types.is_string_dtype(column)


class OwnLabelCodes(BaseEstimator, TransformerMixin):
    """Cells 4 and 7: each part's text columns encoded by their own values."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "OwnLabelCodes":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        clean = X.copy()
        for f in clean.columns:
            if _is_text(clean[f]):
                label = LabelEncoder()
                label.fit(list(clean[f].values))
                clean[f] = label.transform(list(clean[f].values))
        return clean.drop(columns=["ID"])


class AuthorXGB(RegressorMixin, BaseEstimator):
    """Cells 6–8: XGBRegressor() on the bare matrix; the test matrix filled with -999."""

    def __init__(self, random_state: int = 0) -> None:
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y: Any) -> "AuthorXGB":
        self.model_ = xgb.XGBRegressor(random_state=self.random_state, n_jobs=N_JOBS)
        self.model_.fit(X.values, np.asarray(y))
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return np.asarray(self.model_.predict(X.fillna(-999).values))


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    return Pipeline([("encode", OwnLabelCodes()), ("model", AuthorXGB())])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    train, held = frame.loc[~test], frame.loc[test]
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    pipeline.fit(train.drop(columns=[TARGET]), train[TARGET])
    predicted = pipeline.predict(held.drop(columns=[TARGET]))
    return RunResult(float(r2_score(held[TARGET], predicted)), held.index.to_numpy(), predicted)
