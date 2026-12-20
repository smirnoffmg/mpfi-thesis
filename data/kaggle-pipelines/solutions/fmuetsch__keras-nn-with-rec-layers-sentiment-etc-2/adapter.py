"""CES adapter: Kaggle kernel fmuetsch/keras-nn-with-rec-layers-sentiment-etc-2 (E70, 01.11.2026).

mercari-price-suggestion-challenge: the price of a listing. The kernel's script
re-expressed as a scikit-learn Pipeline; the script itself is not executed. Line
numbers are those of keras-nn-with-rec-layers-sentiment-etc-2.py. Despite its title
the script holds no network: it is one LightGBM on sparse text features.

  prepare  — category_name split at "/", the first three parts become category_name,
             subcat_1 and subcat_2 (the author's zip over the split lists, l. 36–38,
             77); gaps in them, brand and description become "missing" (l. 79–83);
             the item quantity from the name by the author's two regular expressions,
             1 where none matches (get_qntys, l. 40–46, 86–87); whether the description
             may speak of pictures (may_have_pictures, l. 49–60, 92); brands and
             category values outside the 3000 most frequent become "missing" (l. 94–97).
             The casts to category (l. 99–101) change no feature.
  features — in the author's stacking order (l. 125–133): shipping as is, then one-hot
             item_condition_id and pics (pd.get_dummies keeps the plain column first,
             l. 121); TF-IDF of the description, 1–3-grams, English stop words, at most
             50 000 terms (l. 109–112); word counts of the brand (CountVectorizer, l. 116);
             word counts of each category level, each with its own vocabulary
             (l. 104–107); the quantity (l. 123).
  model    — log1p(price) (l. 72); LightGBM regression (lr 0.75, depth 3, 32 leaves,
             max_bin 8192, up to 750 rounds, RMSE, stopping after 50 rounds on a 2 %
             split of the training rows, train_test_split random_state 123; l. 137–181),
             back through expm1 (l. 197). The grid search is off (GRID_SEARCH False,
             l. 138): the first value of every grid entry is the one fitted.

The author fits every step before the model on the training rows and the test rows
without a price, concatenated (l. 69), and so does `run`: the steps before the model
see the training part and the holdout's features together, training part first, in
one fit_transform; the model is fitted on the training part. All training rows are kept
(the author drops none priced 0). The author's frame carries the index of each file
(0..n-1 for train, 0..m-1 for test) into the concatenation, and get_qntys aligns its
matches by that index: a train row and the test row with the same number share one
quantity — the last match of the two expressions over both. Prepare keeps this: it
numbers the rows of each part apart (`first_part` rows are the training part).

Seeds: the only draw in the script is the early-stopping split (random_state 123,
l. 135); the model seed of the run is that random_state, so model seed 123 is the
author's run. LightGBM draws nothing here (no bagging, no feature fraction, fewer rows
than its bin sample) and keeps its default seeds. Early stopping uses the callback API
of LightGBM 4 and, as at the author's, watches the training and the validation set;
the training set is not used for stopping. max_bin goes into the parameters
(LightGBM 4's Dataset has no max_bin argument).
LightGBM runs on CES_N_JOBS threads (1 by default); the E71 original ran with
OMP_NUM_THREADS=1.

Not carried over: the author's validation print (l. 183–192: RMSLE of log values on
his 2 % split), the unused Ridge, cross_val_score, MinMaxScaler, joblib, multiprocessing
and the rmsle helper (l. 12–30), timings, LOAD_MODEL (unused), and the submission file.

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
RMSLE on prices, predictions are prices.

Data: the competition's training frame as check-data built it (E65), cached as
<data_dir>/frame.parquet on first load.
"""

import os
import re
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "fmuetsch/keras-nn-with-rec-layers-sentiment-etc-2"
COMPETITION = "mercari-price-suggestion-challenge"
TASK = "regression"
TARGET = "price"
METRIC = "rmsle"
MSS_COLUMNS = ("name", "category_name", "brand_name")  # 20.10/4
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))
NUM_BRANDS = 3000
MAX_FEAT_DESCP = 50000
LEVELS = ("category_name", "subcat_1", "subcat_2")
QNTY_RE = (r"(\d+) ?x [^\d]", r"(\d+) ?pairs?")
PIC_WORD_RE = (re.compile(r"((see(n)?)|( in| the| my))+ (picture(s)?|photo(s)?)", re.IGNORECASE),)


def split_cat(text: Any) -> Any:
    try:
        return text.split("/")
    except AttributeError:
        return (None, None, None)


def get_qntys(data: pd.DataFrame) -> pd.Series:
    """The author's get_qntys: one quantity per index label, the last match wins."""
    matches = [
        data["name"].str.extract(r, flags=re.IGNORECASE, expand=False).dropna().astype(int)
        for r in QNTY_RE
    ]
    found = pd.concat(matches).reset_index().drop_duplicates(subset="index", keep="last")
    return found.set_index("index").iloc[:, 0]


def may_have_pictures(descriptions: pd.Series) -> np.ndarray:
    return np.array(
        [int(any(r.search(d) is not None for r in PIC_WORD_RE)) for d in descriptions]
    )


class Prepare(BaseEstimator, TransformerMixin):
    """l. 77–97. The first `first_part` rows are numbered apart from the rest, as the
    author's two files are, before the quantities are aligned by that number."""

    def __init__(self, num_brands: int = NUM_BRANDS, first_part: int | None = None) -> None:
        self.num_brands = num_brands
        self.first_part = first_part

    def _filled(self, X: pd.DataFrame) -> pd.DataFrame:
        out = X.copy()
        n = len(out) if self.first_part is None else self.first_part
        out.index = np.concatenate([np.arange(n), np.arange(len(out) - n)])
        levels = list(zip(*out["category_name"].astype(object).apply(split_cat)))
        for level, values in zip(LEVELS, levels):
            out[level] = list(values)
        for column in (*LEVELS, "brand_name", "item_description"):
            out[column] = out[column].astype(object).fillna("missing")
        out["qnty"] = get_qntys(out)
        out["qnty"] = out["qnty"].fillna(1)
        out["pics"] = may_have_pictures(out["item_description"])
        return out

    @staticmethod
    def _popular(values: pd.Series, n: int) -> set[Any]:
        return set(values.value_counts().loc[lambda c: c.index != "missing"].index[:n])

    def fit(self, X: pd.DataFrame, y: Any = None) -> "Prepare":
        filled = self._filled(X)
        self.brands_ = self._popular(filled["brand_name"], self.num_brands)
        self.categories_ = self._popular(filled["category_name"], self.num_brands)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = self._filled(X)
        out.loc[~out["brand_name"].isin(self.brands_), "brand_name"] = "missing"
        out.loc[~out["category_name"].isin(self.categories_), "category_name"] = "missing"
        return out.reset_index(drop=True)


class EarlyStoppedLightGBM(RegressorMixin, BaseEstimator):
    """The author's lgb.train call: stopping on a 2 % split of the rows it is given."""

    def __init__(
        self,
        learning_rate: float = 0.75,
        max_depth: int = 3,
        num_leaves: int = 32,
        max_bin: int = 8192,
        num_boost_round: int = 750,
        stopping_rounds: int = 50,
        train_size: float = 0.98,
        random_state: int = 123,
    ) -> None:
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.num_leaves = num_leaves
        self.max_bin = max_bin
        self.num_boost_round = num_boost_round
        self.stopping_rounds = stopping_rounds
        self.train_size = train_size
        self.random_state = random_state

    def fit(self, X: Any, y: Any) -> "EarlyStoppedLightGBM":
        X_fit, X_valid, y_fit, y_valid = train_test_split(
            X, y, random_state=self.random_state, train_size=self.train_size
        )
        params = {
            "learning_rate": self.learning_rate,
            "application": "regression",
            "max_depth": self.max_depth,
            "num_leaves": self.num_leaves,
            "verbosity": -1,
            "metric": "RMSE",
            "max_bin": self.max_bin,
            "num_threads": N_JOBS,
        }
        d_train = lgb.Dataset(X_fit, label=y_fit, params={"max_bin": self.max_bin})
        d_valid = lgb.Dataset(X_valid, label=y_valid, params={"max_bin": self.max_bin})
        self.booster_ = lgb.train(
            params,
            train_set=d_train,
            num_boost_round=self.num_boost_round,
            valid_sets=[d_train, d_valid],
            callbacks=[lgb.early_stopping(self.stopping_rounds, verbose=False)],
        )
        return self

    def predict(self, X: Any) -> np.ndarray:
        return np.asarray(self.booster_.predict(X))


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
            ("shipping", "passthrough", ["shipping"]),
            ("dummies", OneHotEncoder(handle_unknown="ignore"), ["item_condition_id", "pics"]),
            (
                "description",
                TfidfVectorizer(max_features=MAX_FEAT_DESCP, ngram_range=(1, 3), stop_words="english"),
                "item_description",
            ),
            ("brand", CountVectorizer(), "brand_name"),
            ("category", CountVectorizer(), "category_name"),
            ("subcat_1", CountVectorizer(), "subcat_1"),
            ("subcat_2", CountVectorizer(), "subcat_2"),
            ("qnty", "passthrough", ["qnty"]),
        ],
        sparse_threshold=1.0,
    )
    return Pipeline(
        [("prepare", Prepare()), ("features", features), ("model", EarlyStoppedLightGBM())]
    )


def rmsle(y: Any, y0: Any) -> float:
    return float(np.sqrt(np.mean(np.power(np.log1p(y) - np.log1p(y0), 2))))


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    train = frame.loc[~test]
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(prepare__first_part=len(train), **seeded)
    every_row = pd.concat([train, frame.loc[test]]).drop(columns=[TARGET])
    prepare, model = pipeline[:-1], pipeline.steps[-1][1]
    # One fit_transform over every row, then slices, as the author does (cf. the E71 check
    # of sjoly123/2-ridge-2-lgbm-modified-top-100: a separate transform rounds TF-IDF apart).
    features = prepare.fit_transform(every_row)
    n_train, n_test = len(train), int(test.sum())
    model.fit(features[:n_train], np.log1p(train[TARGET]).to_numpy())
    prices = np.expm1(model.predict(features[-n_test:]))
    return RunResult(rmsle(frame.loc[test, TARGET], prices), frame.index[test].to_numpy(), prices)
