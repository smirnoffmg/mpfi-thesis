"""CES adapter: Kaggle kernel sjoly123/2-ridge-2-lgbm-modified-top-100 (E70, 20.10.2026).

mercari-price-suggestion-challenge: the price of a listing. The kernel's script
re-expressed as a scikit-learn Pipeline; the script itself is not executed. Line
numbers are those of 2-ridge-2-lgbm-modified-top-100.py.

  prepare  — category_name split at "/" into three levels, the first three kept, a
             missing one "No Label" (l. 38–41, 92–94); gaps in the levels, brand and
             description become "missing" (l. 44–49); brands outside the 4500 most
             frequent and level values outside the 1200 most frequent become "missing"
             (l. 52–59).
  features — shipping as is, then one-hot item_condition_id (l. 134–135), TF-IDF of the
             description, 1–2-grams, English stop words, at most 1 200 000 terms
             (l. 125–128), one-hot brand (l. 131–132), word counts of each category
             level (l. 120–123), word 1–2-gram counts of the name, min_df 10, English
             stop words (l. 116–118), stacked in the author's order (l. 137).
  model    — log1p(price) (l. 84), rows priced below 1 left out of training (l. 79–81);
             0.2·Ridge(alpha 0.6, tol 0.01, max_iter 100) + 0.2·Ridge(solver sag)
             + 0.3·LightGBM(lr 0.65, depth 3, 60 leaves, bagging_fraction 0.5, up to
             7500 rounds, stopping after 1000 on a 10 % split, seed 144) + 0.3·LightGBM
             (lr 0.85, depth 3, 130 leaves, up to 5000 rounds, stopping after 500 on a
             10 % split, seed 101) (l. 145–209), back through expm1 (l. 211).

The author fits the prepare step and the vectorizers on every row he has — training
rows, those priced below 1 and the test rows without a price (l. 85–88) — and so does
`run`: the steps before the model are fitted on the training part and the holdout's
features together, in the author's order; the model on training rows priced from 1.
The E71 check found this missing (20.10). LightGBM's bagging_fraction without bagging_freq
draws no bags, in 4.7.0 as in the author's time. Early stopping uses the current
callback API. The splits the author stops on keep his seeds (144, 101); the model seed
of the run replaces his model seeds.

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
RMSLE (the author's `rmsle`, l. 31–33), predictions are prices.

Data: the competition's training frame as check-data built it (E65), cached as
<data_dir>/frame.parquet on first load.
"""

import os
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import VotingRegressor
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "sjoly123/2-ridge-2-lgbm-modified-top-100"
COMPETITION = "mercari-price-suggestion-challenge"
TASK = "regression"
TARGET = "price"
METRIC = "rmsle"
MSS_COLUMNS = ("name", "category_name", "brand_name")  # 20.10/4
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))
NUM_BRANDS = 4500
NUM_CATEGORIES = 1200
LEVELS = ("general_cat", "subcat_1", "subcat_2")


class Prepare(BaseEstimator, TransformerMixin):
    def __init__(self, num_brands: int = NUM_BRANDS, num_categories: int = NUM_CATEGORIES) -> None:
        self.num_brands = num_brands
        self.num_categories = num_categories

    @staticmethod
    def _filled(X: pd.DataFrame) -> pd.DataFrame:
        out = X.copy()
        parts = out["category_name"].astype(object).str.split("/")
        for i, level in enumerate(LEVELS):
            out[level] = parts.str[i].where(parts.notna(), "No Label")
        for column in (*LEVELS, "brand_name", "item_description"):
            out[column] = out[column].astype(object).fillna("missing")
        return out

    @staticmethod
    def _popular(values: pd.Series, n: int) -> set[Any]:
        return set(values.value_counts().loc[lambda c: c.index != "missing"].index[:n])

    def fit(self, X: pd.DataFrame, y: Any = None) -> "Prepare":
        filled = self._filled(X)
        self.brands_ = self._popular(filled["brand_name"], self.num_brands)
        self.levels_ = {level: self._popular(filled[level], self.num_categories) for level in LEVELS}
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = self._filled(X)
        out.loc[~out["brand_name"].isin(self.brands_), "brand_name"] = "missing"
        for level, popular in self.levels_.items():
            out.loc[~out[level].isin(popular), level] = "missing"
        return out


class EarlyStoppedLightGBM(RegressorMixin, BaseEstimator):
    """The author's lgb.train call: stopping on a 10 % split of the rows it is given."""

    def __init__(
        self,
        learning_rate: float = 0.1,
        max_depth: int = -1,
        num_leaves: int = 31,
        bagging_fraction: float = 1.0,
        num_boost_round: int = 100,
        stopping_rounds: int = 10,
        valid_seed: int = 0,
        random_state: int = 0,
    ) -> None:
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.num_leaves = num_leaves
        self.bagging_fraction = bagging_fraction
        self.num_boost_round = num_boost_round
        self.stopping_rounds = stopping_rounds
        self.valid_seed = valid_seed
        self.random_state = random_state

    def fit(self, X: Any, y: Any) -> "EarlyStoppedLightGBM":
        X_fit, X_valid, y_fit, y_valid = train_test_split(
            X, y, test_size=0.1, random_state=self.valid_seed
        )
        params = {
            "learning_rate": self.learning_rate,
            "application": "regression",
            "max_depth": self.max_depth,
            "num_leaves": self.num_leaves,
            "verbosity": -1,
            "metric": "RMSE",
            "data_random_seed": self.random_state,
            "seed": self.random_state,
            "bagging_fraction": self.bagging_fraction,
            "nthread": N_JOBS,
            "deterministic": True,
        }
        fit_set = lgb.Dataset(X_fit, label=y_fit)
        self.booster_ = lgb.train(
            params,
            fit_set,
            num_boost_round=self.num_boost_round,
            valid_sets=[fit_set, lgb.Dataset(X_valid, label=y_valid, reference=fit_set)],
            callbacks=[lgb.early_stopping(self.stopping_rounds, verbose=False)],
        )
        return self

    def predict(self, X: Any) -> np.ndarray:
        return np.asarray(self.booster_.predict(X, num_iteration=self.booster_.best_iteration))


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
            ("shipping", "passthrough", ["shipping"]),
            ("condition", OneHotEncoder(handle_unknown="ignore"), ["item_condition_id"]),
            (
                "description",
                TfidfVectorizer(max_features=1_200_000, ngram_range=(1, 2), stop_words="english"),
                "item_description",
            ),
            ("brand", OneHotEncoder(handle_unknown="ignore"), ["brand_name"]),
            ("category1", CountVectorizer(), "general_cat"),
            ("category2", CountVectorizer(), "subcat_1"),
            ("category3", CountVectorizer(), "subcat_2"),
            ("name", CountVectorizer(min_df=10, ngram_range=(1, 2), stop_words="english"), "name"),
        ],
        sparse_threshold=1.0,
    )
    blend = VotingRegressor(
        [
            ("ridge", Ridge(alpha=0.6, max_iter=100, tol=0.01, random_state=101)),
            ("ridge_sag", Ridge(solver="sag", random_state=0)),
            (
                "lgbm",
                EarlyStoppedLightGBM(
                    learning_rate=0.65, max_depth=3, num_leaves=60, bagging_fraction=0.5,
                    num_boost_round=7500, stopping_rounds=1000, valid_seed=144, random_state=1,
                ),
            ),
            (
                "lgbm2",
                EarlyStoppedLightGBM(
                    learning_rate=0.85, max_depth=3, num_leaves=130, bagging_fraction=1.0,
                    num_boost_round=5000, stopping_rounds=500, valid_seed=101, random_state=2,
                ),
            ),
        ],
        weights=[0.2, 0.2, 0.3, 0.3],
    )
    return Pipeline([("prepare", Prepare()), ("features", features), ("model", blend)])


def rmsle(y: Any, y0: Any) -> float:
    return float(np.sqrt(np.mean(np.power(np.log1p(y) - np.log1p(y0), 2))))


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    train = frame.loc[~test & (frame[TARGET] >= 1.0)]
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    cheap = frame.loc[~test & (frame[TARGET] < 1.0)]
    every_row = pd.concat([train, cheap, frame.loc[test]]).drop(columns=[TARGET])
    prepare, model = pipeline[:-1], pipeline.steps[-1][1]
    # One fit_transform over every row, then slices, as the author does: a separate transform
    # rounds TF-IDF differently in the last digit, and LightGBM's early stopping follows it.
    features = prepare.fit_transform(every_row)
    n_train, n_test = len(train), int(test.sum())
    model.fit(features[:n_train], np.log1p(train[TARGET]))
    prices = np.expm1(model.predict(features[-n_test:]))
    return RunResult(rmsle(frame.loc[test, TARGET], prices), frame.index[test].to_numpy(), prices)
