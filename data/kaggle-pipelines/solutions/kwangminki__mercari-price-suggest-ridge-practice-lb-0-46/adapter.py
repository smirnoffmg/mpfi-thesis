"""CES adapter: Kaggle kernel kwangminki/mercari-price-suggest-ridge-practice-lb-0-46 (E70).

mercari-price-suggestion-challenge: the price of a listing. The notebook's Ridge model
re-expressed as a scikit-learn Pipeline; the notebook is not executed. Cell numbers are
those of mercari-price-suggest-ridge-practice-lb-0-46.ipynb.

  prepare  — category_name split at "/" into category_1..3, the first three parts kept,
             a missing category "Null" in all three (cells 18–19); gaps in brand_name and
             item_description become "Null" (cells 22, 25).
  features — word counts of the name (CountVectorizer, defaults), TF-IDF of the
             description, 1–3-grams, English stop words, at most 50 000 terms (cell 32);
             one-hot brand_name, item_condition_id, shipping, category_1, category_2,
             category_3 (cell 34), stacked in the author's order (cell 38).
  model    — Ridge(solver lsqr, fit_intercept False, alpha 1) on log1p(price) (cells 15,
             40), back through expm1 (cell 41).

The author fits the vectorizers and encoders on the training rows and the test rows
together (cell 29), and so does `run`: one fit_transform over the training part and the
holdout's features, in that order, then slices. The author slices at the 1 482 535 rows
of the full Kaggle train (cell 38); on our parts that number would put every row into
training, so the slice is at the training part's size, the same patch as in the E71
original (patches.md). train_id is dropped (cell 29). The model is deterministic (lsqr
draws nothing); the model seed has nothing to move.

Not carried over: printing and plots (cells 4, 7–10, 13–14, 16, 21, 23–24, 26, 35, 43),
unpacking the archives (cell 5), the submission file (cell 42).

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
RMSLE, predictions are prices.

Data: the competition's training frame as check-data built it (E65), cached as
<data_dir>/frame.parquet on first load.
"""

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "kwangminki/mercari-price-suggest-ridge-practice-lb-0-46"
COMPETITION = "mercari-price-suggestion-challenge"
TASK = "regression"
TARGET = "price"
METRIC = "rmsle"
MSS_COLUMNS = ("name", "category_name", "brand_name")  # 20.10/4
SPLIT_SEED = kaggle.SPLIT_SEED

LEVELS = ("category_1", "category_2", "category_3")


def _split(category_name: Any) -> list[Any]:
    try:
        return category_name.split('/')
    except AttributeError:
        return ['Null', 'Null', 'Null']


class Prepare(BaseEstimator, TransformerMixin):
    def fit(self, X: pd.DataFrame, y: Any = None) -> "Prepare":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = X.astype({c: object for c in X.columns if pd.api.types.is_string_dtype(X[c])})
        parts = [_split(value) for value in out["category_name"]]
        for i, level in enumerate(LEVELS):
            out[level] = [p[i] for p in parts]
        for column in ("brand_name", "category_name", "item_description"):
            out[column] = out[column].fillna(value='Null')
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
    features = ColumnTransformer(
        [
            ("name", CountVectorizer(), "name"),
            (
                "description",
                TfidfVectorizer(max_features=50000, ngram_range=(1, 3), stop_words='english'),
                "item_description",
            ),
            ("brand", OneHotEncoder(), ["brand_name"]),
            ("condition", OneHotEncoder(), ["item_condition_id"]),
            ("shipping", OneHotEncoder(), ["shipping"]),
            ("category1", OneHotEncoder(), ["category_1"]),
            ("category2", OneHotEncoder(), ["category_2"]),
            ("category3", OneHotEncoder(), ["category_3"]),
        ],
        sparse_threshold=1.0,
    )
    model = Ridge(solver="lsqr", fit_intercept=False)
    return Pipeline([("prepare", Prepare()), ("features", features), ("model", model)])


def rmsle(y: Any, y0: Any) -> float:
    return float(np.sqrt(np.mean(np.power(np.log1p(y) - np.log1p(y0), 2))))


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    train, held = frame.loc[~test], frame.loc[test]
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    every_row = pd.concat([train, held]).drop(columns=[TARGET, "train_id"])
    prepare, model = pipeline[:-1], pipeline.steps[-1][1]
    features = prepare.fit_transform(every_row)
    n_train = len(train)
    model.fit(features[:n_train], np.log1p(train[TARGET]))
    prices = np.expm1(model.predict(features[n_train:]))
    return RunResult(rmsle(held[TARGET], prices), held.index.to_numpy(), prices)
