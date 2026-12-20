"""CES adapter: Kaggle kernel apapiu/ridge-script (E70, 05.11.2026).

mercari-price-suggestion-challenge: the price of a listing. The kernel's script
re-expressed as a scikit-learn Pipeline; the script itself is not executed. Line
numbers are those of original/ridge-script.py.

  prepare  — a missing category_name becomes "Other" (l. 34), a missing brand_name
             "unknown" (l. 35); brands outside the 2500 most frequent (NUM_BRANDS,
             l. 15, 37–38) become "Other"; a missing item_description "None" (l. 40).
  features — stacked in the author's order (l. 67–71): shipping as is, then one-hot
             item_condition_id (l. 63–65; pd.get_dummies keeps the plain shipping
             column before the dummies of the categorical item_condition_id), TF-IDF of
             the description, 1–3-grams, English stop words, at most 50 000 terms
             (l. 17, 54–57), one-hot brand (LabelBinarizer, l. 59–61), word counts of
             category_name (l. 50–52), word counts of the name, min_df 10 (l. 16, 46–47).
  model    — Ridge(solver lsqr, fit_intercept False) (l. 77) on log1p(price) (l. 26),
             back through expm1 (l. 85).

The author fits the brand list and every vectorizer on the training and test rows
together (l. 24, 37–61), and so does `run`: one fit_transform over the training part
followed by the holdout's features, in the author's order, then slices. Every block of the stack
is CSR, as in the author's scipy.sparse.hstack, so the matrix keeps the vectorizers'
own index order; the E71 check found a dense shipping block sorting it (20.10/8 case,
fixed). Ridge's lsqr solver draws nothing at random, so the model seed changes nothing.
Rows priced 0 stay in training, as the author keeps them.

Not transferred: the memory printouts (l. 32, 44), the unused `unique_categories`
(l. 49), the shape printout (l. 73–74) and the submission file (l. 85–86).

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
RMSLE, predictions are prices.

Data: the competition's training frame as check-data built it (E65), cached as
<data_dir>/frame.parquet on first load.
"""

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "apapiu/ridge-script"
COMPETITION = "mercari-price-suggestion-challenge"
TASK = "regression"
TARGET = "price"
METRIC = "rmsle"
MSS_COLUMNS = ("name", "category_name", "brand_name")  # 20.10/4
SPLIT_SEED = kaggle.SPLIT_SEED

NUM_BRANDS = 2500
NAME_MIN_DF = 10
MAX_FEAT_DESCP = 50000


class Prepare(BaseEstimator, TransformerMixin):
    def __init__(self, num_brands: int = NUM_BRANDS) -> None:
        self.num_brands = num_brands

    @staticmethod
    def _filled(X: pd.DataFrame) -> pd.DataFrame:
        out = X.copy()
        out["category_name"] = out["category_name"].astype(object).fillna("Other")
        out["brand_name"] = out["brand_name"].astype(object).fillna("unknown")
        out["item_description"] = out["item_description"].astype(object).fillna("None")
        return out

    def fit(self, X: pd.DataFrame, y: Any = None) -> "Prepare":
        self.brands_ = self._filled(X)["brand_name"].value_counts().index[: self.num_brands]
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = self._filled(X)
        out.loc[~out["brand_name"].isin(self.brands_), "brand_name"] = "Other"
        return out


def _as_csr(X: pd.DataFrame) -> sparse.csr_matrix:
    return sparse.csr_matrix(X.to_numpy(dtype=float))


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
            # A sparse shipping column keeps every block CSR, so the stack joins them row by row
            # in each vectorizer's own index order, as the author's scipy.sparse.hstack does; a
            # dense block sends the stack through COO, which sorts the indices, and lsqr then sums
            # in another order (E71: median relative difference 0.0023 on equal values).
            ("shipping", FunctionTransformer(_as_csr, feature_names_out="one-to-one"), ["shipping"]),
            ("condition", OneHotEncoder(handle_unknown="ignore"), ["item_condition_id"]),
            (
                "description",
                TfidfVectorizer(
                    max_features=MAX_FEAT_DESCP, ngram_range=(1, 3), stop_words="english"
                ),
                "item_description",
            ),
            ("brand", OneHotEncoder(handle_unknown="ignore"), ["brand_name"]),
            ("category", CountVectorizer(), "category_name"),
            ("name", CountVectorizer(min_df=NAME_MIN_DF), "name"),
        ],
        sparse_threshold=1.0,
    )
    model = Ridge(solver="lsqr", fit_intercept=False)
    return Pipeline([("prepare", Prepare()), ("features", features), ("model", model)])


def rmsle(y: Any, y0: Any) -> float:
    return float(np.sqrt(np.mean(np.power(np.log1p(y) - np.log1p(y0), 2))))


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    train = frame.loc[~test]
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    every_row = pd.concat([train, frame.loc[test]]).drop(columns=[TARGET])
    prepare, model = pipeline[:-1], pipeline.steps[-1][1]
    features = prepare.fit_transform(every_row)
    n_train, n_test = len(train), int(test.sum())
    model.fit(features[:n_train], np.log1p(train[TARGET]))
    prices = np.expm1(model.predict(features[-n_test:]))
    return RunResult(rmsle(frame.loc[test, TARGET], prices), frame.index[test].to_numpy(), prices)
