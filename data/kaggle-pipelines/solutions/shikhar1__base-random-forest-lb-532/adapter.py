"""CES adapter: Kaggle kernel shikhar1/base-random-forest-lb-532 (E70, 04.11.2026).

mercari-price-suggestion-challenge: the price of a listing. The notebook's random forest
re-expressed as a scikit-learn Pipeline; the notebook is not executed. Cell numbers are
those of base-random-forest-lb-532.ipynb.

  encode — train_id and test_id renamed to id (cells 26, 28), the training rows and the
           test rows stacked (cell 31), name, category_name and brand_name turned into the
           codes of a category over both parts together, a gap -1 (cells 32, 34–36),
           item_description dropped (cell 33); the columns stay in the author's order
           id, name, item_condition_id, category_name, brand_name, shipping (cells 40–42).
  model  — RandomForestRegressor(min_samples_leaf 3, 200 trees) (cell 53) on log(price),
           a price of 0 left at 0 (cell 46); predictions back through exp (cell 55).

The author codes the categories over the training and test rows together, and so does
`run`: the encode step is fitted on the training part and the holdout's features
stacked, in the author's order. The id column is a feature, as in the author's model.
The author leaves the forest unseeded; the run's model seed is its random_state (01.11 a).
The forest is fitted on CES_N_JOBS threads and predicts on one (the trees are the same
either way; on threads the sum of the trees' predictions differs in the last bit from run
to run of one seed).
Not transferred: the first per-part category casts (cells 14–15, recast in cell 32),
displays and counts (cells 7–11, 16–21, 27, 29, 38–39, 43–44, 47, 56), the training R²
(cell 53, printed only), the data/tmp folder and the commented feather caches (cells
22–23, 25, 48–50), the submission file (cells 57–59).

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
RMSLE (the competition's), predictions are prices.

Data: the competition's training frame as check-data built it (E65), cached as
<data_dir>/frame.parquet on first load.
"""

import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "shikhar1/base-random-forest-lb-532"
COMPETITION = "mercari-price-suggestion-challenge"
TASK = "regression"
TARGET = "price"
METRIC = "rmsle"
MSS_COLUMNS = ("name", "category_name", "brand_name")  # 20.10/4
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))
CODED = ("name", "category_name", "brand_name")


class CombinedCodes(BaseEstimator, TransformerMixin):
    """Cells 31–42: category codes over every row it is given at once."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "CombinedCodes":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = X.rename(columns={"train_id": "id"}).drop(columns=["item_description"])
        for column in CODED:
            out[column] = out[column].astype("category").cat.codes
        return out


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    return Pipeline(
        [
            ("encode", CombinedCodes()),
            ("model", RandomForestRegressor(n_jobs=N_JOBS, min_samples_leaf=3, n_estimators=200)),
        ]
    )


def rmsle(y: Any, y0: Any) -> float:
    return float(np.sqrt(np.mean(np.power(np.log1p(y) - np.log1p(y0), 2))))


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    train, held = frame.loc[~test], frame.loc[test]
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    prepare, model = pipeline[:-1], pipeline.steps[-1][1]
    features = prepare.fit_transform(pd.concat([train, held]).drop(columns=[TARGET]))
    target = train[TARGET].apply(lambda x: np.log(x) if x > 0 else x)
    model.fit(features.iloc[: len(train)], target)
    # Threads add the trees' predictions in the order they finish, which moves the last bit
    # between two runs of one seed; one thread adds them in tree order.
    model.set_params(n_jobs=1)
    prices = np.exp(model.predict(features.iloc[len(train):]))
    return RunResult(rmsle(held[TARGET], prices), held.index.to_numpy(), prices)
