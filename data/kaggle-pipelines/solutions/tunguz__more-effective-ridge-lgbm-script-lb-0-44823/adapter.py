"""CES adapter: Kaggle kernel tunguz/more-effective-ridge-lgbm-script-lb-0-44823 (E70, 01.11.2026).

mercari-price-suggestion-challenge: the price of a listing. The kernel's script
re-expressed as a scikit-learn Pipeline; the script itself is not executed. Line
numbers are those of more-effective-ridge-lgbm-script-lb-0-44823.py.

  prepare  — gaps in category_name, brand_name and item_description become "missing"
             (l. 20–23, 57); brands outside the 4004 most frequent become "missing", and so
             do categories outside the 4004 most frequent — the author cuts categories by
             NUM_BRANDS, NUM_CATEGORIES (1001) is never used; kept (l. 26–30, 60).
  features — shipping as is, then one-hot item_condition_id (l. 84–85; pd.get_dummies keeps
             the untouched shipping column first), TF-IDF of the description, 1–3-grams,
             English stop words, at most 3 terms (l. 17, 74–77), one-hot brand (LabelBinarizer,
             l. 80–81), word counts of category_name (l. 70–71), word counts of the name,
             min_df 10 (l. 66–67), stacked in the author's order (l. 88).
  model    — log1p(price) (l. 49); 0.57·LightGBM (regression, lr 0.75, depth 3, 100 leaves,
             3200 rounds, no validation and no early stopping; l. 95–110) + 0.43·Ridge(solver
             sag, random_state 205; l. 113–116), back through expm1 (l. 120). The weights sum
             to one, so VotingRegressor's weighted mean is the author's sum.

The author fits the prepare step and the vectorizers on every row he has — training and
test rows (l. 50) — and so does `run`: the steps before the model are fitted on the
training part and the holdout's features together, in the author's order, with one
fit_transform, then sliced; the model on the training part. The author's LightGBM has no
seed and draws nothing (no bagging, no feature fraction, fewer rows than the bin sample),
so the run's model seed reaches it without effect; it replaces the Ridge seed 205. In
the E71 check no seed changed a prediction (sag converges to the same weights).
LightGBM on one thread, deterministic. The feature matrix keeps the author's storage
order: the vectorizers leave the column indices of a row unsorted, the author's hstack of
CSR blocks keeps them so, and LightGBM and sag sum in that order; a ColumnTransformer with
a dense passthrough column sorts them, which the E71 check found as a 0.043 gap (01.11).

Not carried over: timing prints, gc, the commented-out validation split (l. 94–97), the
submission file (l. 121). `train_test_split`, `cross_val_score` and `NUM_CATEGORIES` are
imported or defined and unused.

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
RMSLE, predictions are prices.

Data: the competition's training frame as check-data built it (E65), cached as
<data_dir>/frame.parquet on first load.
"""

import os
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import VotingRegressor
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "tunguz/more-effective-ridge-lgbm-script-lb-0-44823"
COMPETITION = "mercari-price-suggestion-challenge"
TASK = "regression"
TARGET = "price"
METRIC = "rmsle"
MSS_COLUMNS = ("name", "category_name", "brand_name")  # 20.10/4
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))
NUM_BRANDS = 4004


class Prepare(BaseEstimator, TransformerMixin):
    def __init__(self, num_brands: int = NUM_BRANDS, num_categories: int = NUM_BRANDS) -> None:
        self.num_brands = num_brands
        self.num_categories = num_categories

    @staticmethod
    def _filled(X: pd.DataFrame) -> pd.DataFrame:
        out = X.copy()
        for column in ("category_name", "brand_name", "item_description"):
            out[column] = out[column].astype(object).fillna("missing")
        return out

    @staticmethod
    def _popular(values: pd.Series, n: int) -> set[Any]:
        return set(values.value_counts().loc[lambda c: c.index != "missing"].index[:n])

    def fit(self, X: pd.DataFrame, y: Any = None) -> "Prepare":
        filled = self._filled(X)
        self.brands_ = self._popular(filled["brand_name"], self.num_brands)
        self.categories_ = self._popular(filled["category_name"], self.num_categories)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = self._filled(X)
        out.loc[~out["brand_name"].isin(self.brands_), "brand_name"] = "missing"
        out.loc[~out["category_name"].isin(self.categories_), "category_name"] = "missing"
        return out


def _sparse(X: Any) -> csr_matrix:
    return csr_matrix(np.asarray(X, dtype=float))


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
            # pd.get_dummies keeps the untouched shipping column before the dummies; LightGBM
            # breaks ties between equal splits by column position, so the order matters.
            # A sparse block, not passthrough: with every block CSR, scipy stacks them as the
            # author's hstack does and keeps the vectorizers' unsorted index order within a
            # row; a dense block sends hstack through COO, which sorts it, and LightGBM and
            # sag sum in storage order (E71).
            ("shipping", FunctionTransformer(_sparse), ["shipping"]),
            ("condition", OneHotEncoder(handle_unknown="ignore"), ["item_condition_id"]),
            (
                "description",
                TfidfVectorizer(max_features=3, ngram_range=(1, 3), stop_words="english"),
                "item_description",
            ),
            ("brand", OneHotEncoder(handle_unknown="ignore"), ["brand_name"]),
            ("category", CountVectorizer(), "category_name"),
            ("name", CountVectorizer(min_df=10), "name"),
        ],
        sparse_threshold=1.0,
    )
    blend = VotingRegressor(
        [
            (
                "lgbm",
                lgb.LGBMRegressor(
                    objective="regression", learning_rate=0.75, max_depth=3, num_leaves=100,
                    n_estimators=3200, random_state=0, n_jobs=N_JOBS, deterministic=True,
                    verbosity=-1,
                ),
            ),
            ("ridge", Ridge(solver="sag", random_state=205)),
        ],
        weights=[0.57, 0.43],
    )
    return Pipeline([("prepare", Prepare()), ("features", features), ("model", blend)])


def rmsle(y: Any, y0: Any) -> float:
    return float(np.sqrt(np.mean(np.power(np.log1p(y) - np.log1p(y0), 2))))


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    train = frame.loc[~test]
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    every_row = pd.concat([train, frame.loc[test]]).drop(columns=[TARGET])
    prepare, model = pipeline[:-1], pipeline.steps[-1][1]
    # One fit_transform over every row, then slices, as the author does: a separate transform
    # rounds TF-IDF differently in the last digit.
    features = prepare.fit_transform(every_row)
    n_train = len(train)
    model.fit(features[:n_train], np.log1p(train[TARGET]))
    prices = np.expm1(model.predict(features[n_train:]))
    return RunResult(rmsle(frame.loc[test, TARGET], prices), frame.index[test].to_numpy(), prices)
