"""CES adapter: Kaggle kernel bguberfain/naive-catboost (E70, 02.11.2026).

mercari-price-suggestion-challenge: the price of a listing. The notebook's model
re-expressed as a scikit-learn Pipeline; the notebook is not executed. Cell numbers are
those of naive-catboost.ipynb.

  factorize — the four categorical columns item_condition_id, category_name, brand_name,
              shipping (cell 5); category_name and brand_name coded by the author's
              factorize with min_count 50 (cell 6): values seen at least 50 times in the
              training rows get their rank in sorted order, a gap -1, everything else
              (rarer values, values unseen in training) the "other" code len(cat_ids).
              The author counts the test column too but never uses that count.
  model     — CatBoostRegressor on all four columns as categorical features (cell 8):
              nan_mode Min, RMSE, 200 iterations, learning rate 1.0, depth 11 (cells 9–10),
              on log(price + 1) (cell 5); predictions clipped at 0 and back through
              exp(x) − 1 (cell 11).

Behaviour on today's libraries (20.10/7), the same as the E71 check gives the original:
CatBoost 1.2 refuses real-valued categorical features, and the factorized columns are
floats (map leaves NaN for the "other" values before fillna), so the four columns are
cast to int — the same codes; the author's CatBoost of 2017 took them as they were.
`column_description` of the author's Pool (a list of column names, not a file) is not
passed: CatBoost 1.2 accepts it only with a file path, the 2017 Pool ignored it for a
frame.

The author sets no seed; CatBoost's default is 0, and here the run's model seed takes
its place (decision 01.11 (a)). CatBoost on N_JOBS threads.

Not carried over: the sample and the histogram of log prices (cells 3–4), the category
counts (cell 7), the commented-out half-sample and cross-validation (cells 8–9; with it
best_iter stays at 200), the submission file and its head (cells 11–12).

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
RMSLE, predictions are prices.

Data: the competition's training frame as check-data built it (E65), cached as
<data_dir>/frame.parquet on first load.
"""

import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "bguberfain/naive-catboost"
COMPETITION = "mercari-price-suggestion-challenge"
TASK = "regression"
TARGET = "price"
METRIC = "rmsle"
MSS_COLUMNS = ("name", "category_name", "brand_name")  # 20.10/4
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))
CATEGORICAL = ["item_condition_id", "category_name", "brand_name", "shipping"]
FACTORIZED = ("category_name", "brand_name")


class Factorize(BaseEstimator, TransformerMixin):
    """Cells 5–6: the four columns, two of them coded by the training part's counts."""

    def __init__(self, min_count: int = 50) -> None:
        self.min_count = min_count

    def fit(self, X: pd.DataFrame, y: Any = None) -> "Factorize":
        self.cat_ids_ = {}
        for col in FACTORIZED:
            counts = X[col].value_counts()
            kept = set(counts[(counts >= self.min_count)].index)
            cat_ids: dict[Any, int] = {k: i for i, k in enumerate(sorted(kept))}
            cat_ids[np.nan] = -1
            self.cat_ids_[col] = cat_ids
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = X[CATEGORICAL].copy()
        for col, cat_ids in self.cat_ids_.items():
            out[col] = out[col].map(cat_ids)
            out[col] = out[col].fillna(len(cat_ids))
        return out.astype(int)


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    model = CatBoostRegressor(
        nan_mode="Min", loss_function="RMSE", iterations=200, learning_rate=1.0, depth=11,
        cat_features=list(range(len(CATEGORICAL))), random_seed=0, thread_count=N_JOBS,
        verbose=False, allow_writing_files=False,
    )
    return Pipeline([("factorize", Factorize()), ("model", model)])


def rmsle(y: Any, y0: Any) -> float:
    return float(np.sqrt(np.mean(np.power(np.log1p(y) - np.log1p(y0), 2))))


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    train, held = frame.loc[~test], frame.loc[test]
    pipeline = pipeline.set_params(model__random_seed=model_seed)
    pipeline.fit(train.drop(columns=[TARGET]), np.log(train[TARGET] + 1))
    log_price = pipeline.predict(held.drop(columns=[TARGET])).clip(0)
    prices = np.exp(log_price) - 1
    return RunResult(rmsle(held[TARGET], prices), held.index.to_numpy(), prices)
