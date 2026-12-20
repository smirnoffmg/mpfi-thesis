"""CES adapter: Kaggle kernel anttip/wordbatch-ftrl-fm-lgb-lbl-0-42555 (E70, 01.11.2026).

mercari-price-suggestion-challenge: the price of a listing. The kernel's script
re-expressed as a scikit-learn Pipeline; the script itself is not executed. Line
numbers are those of wordbatch-ftrl-fm-lgb-lbl-0-42555.py.

  prepare  — category_name split at "/" into three levels, a missing one "No Label"
             (l. 39–43, 112–114); gaps in the levels, brand and description become
             "missing" (l. 46–51, 117); brands outside the 4500 most frequent and level
             values outside the 1200 most frequent become "missing" (l. 28–29, 54–62,
             120). The cast of the levels and item_condition_id to category (l. 65–69,
             123) changes no feature.
  features — in the author's stacking order (l. 162): shipping as is, then one-hot
             item_condition_id (l. 157–158, pd.get_dummies keeps the plain column
             first); hashed word 1–2-grams of the description, weights 1.0/1.0, term
             counts, l2 norm, 2**28 buckets (WordBatch WordBag, l. 143–148); one-hot
             brand (LabelBinarizer, l. 153–154); word counts of each category level
             (CountVectorizer, l. 136–139); hashed binary word 1–2-grams of the name,
             weights 1.5/1.0, no norm, 2**29 buckets (l. 126–131). Texts go through the
             author's normalize_text: non-alphanumerics to spaces, lower case, words of
             one letter and NLTK English stop words dropped (l. 73–80). Hashed columns
             in fewer than two rows are dropped per text (l. 133, 150), then every
             column in fewer than two rows (l. 171–174).
  model    — log1p(price) (l. 104), rows priced below 1 left out of training (l. 99–102);
             0.2·FTRL(alpha 0.01, beta 0.1, L1 1e-5, L2 1.0, 50 passes) (l. 184–186)
             + 0.5·FM_FTRL(alpha 0.01, beta 0.01, L1 1e-5, L2 0.1, alpha_fm 0.01,
             L2_fm 0, init_fm 0.01, 200 factors, e_noise 1e-4, 15 passes) (l. 195–198)
             + 0.3·LightGBM(lr 0.6, depth 4, 31 leaves, bagging 0.6 every 5,
             feature_fraction 0.6, min_data_in_leaf 100, max_bin 31, 6000 rounds) on
             the columns present in more than 100 rows (l. 207–242) (l. 252), back
             through expm1 (l. 254).

The author fits the prepare step, the vectorizers and both column filters on every row
he has — training rows, those priced below 1 and the test rows without a price
(l. 105, 173, 225) — and so does `run`: the steps before the model and the LightGBM
column filter see the training part and the holdout's features together, in the
author's order; the models are fitted on training rows priced from 1. The hashing
extractor holds no state (its dictionary is frozen, l. 130, 147).

FTRL and FM_FTRL are wordbatch's own (l. 20–23), wrapped as sklearn estimators. The
author's wordbatch is the one of the competition's time (he is its author; l. 17–19).
wordbatch 1.3.0 from PyPI (September 2017) is vendored in vendor/wordbatch-1.3.0:
built against Cython 3 with language_level 2 (its .pyx files use the print statement)
and without OpenMP (Apple clang has none), so FM_FTRL's threads=4 runs in one thread;
the numbers are those of its serial loop. Library logic is unchanged. The original in
the E71 check runs on the same build. WordBatch's procs=8 multiprocessing is replaced
by its serial method: the same matrix. The author's early stopping watches only the
training set (l. 236, 241–242); LightGBM 4.7 disables it with a warning, so all 6000
rounds run, in the adapter as in the original. Not carried over: the develop branch
(l. 31–32, 181–182, 188–190, 200–202, 232–233, 237–239, 244–246, validation prints),
timings, gc and the submission file (l. 255).

Seeds: FM_FTRL's initialisation and noise seed (default 0 at the author) is the model
seed s; LightGBM's data_random_seed, feature_fraction_seed and bagging_seed are s + 1,
s + 2, s + 3 — at s = 0 the author's 1 (l. 214) and LightGBM's defaults 2 and 3. Model
seed 0 is the author's run. FTRL draws nothing.

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
RMSLE (the author's `rmsle`, l. 34–36), predictions are prices.

Data: the competition's training frame as check-data built it (E65), cached as
<data_dir>/frame.parquet on first load; NLTK's stop word list is downloaded to
<data_dir>/nltk_data the same way.
"""

import os
import re
from pathlib import Path
from typing import Any

import lightgbm as lgb
import nltk
import numpy as np
import pandas as pd
import scipy.sparse as ssp
import wordbatch
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from wordbatch.extractors import WordBag
from wordbatch.models import FM_FTRL, FTRL

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "anttip/wordbatch-ftrl-fm-lgb-lbl-0-42555"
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

_NON_ALPHANUMS = re.compile("[^A-Za-z0-9]+")
_stopwords: dict[str, int] = {}


def _ensure_stopwords(data_dir: Path) -> None:
    nltk_dir = Path(data_dir) / "nltk_data"
    if not (nltk_dir / "corpora" / "stopwords").exists():
        nltk.download("stopwords", download_dir=str(nltk_dir), quiet=True)
    if str(nltk_dir) not in nltk.data.path:
        nltk.data.path.insert(0, str(nltk_dir))


def normalize_text(text: str) -> str:
    if not _stopwords:
        from nltk.corpus import stopwords

        _stopwords.update({x: 1 for x in stopwords.words("english")})
    return " ".join(
        x
        for x in _NON_ALPHANUMS.sub(" ", text).lower().strip().split(" ")
        if len(x) > 1 and x not in _stopwords
    )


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
        out["name"] = out["name"].astype(object)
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


def _frequent_columns(X: Any, more_than: int) -> np.ndarray:
    """The author's mask np.clip(getnnz(axis=0) - t, 0, 1): columns stored in more than t rows."""
    columns, counts = np.unique(ssp.csr_matrix(X).indices, return_counts=True)
    mask = np.zeros(X.shape[1], dtype=bool)
    mask[columns[counts > more_than]] = True
    return mask


class WordBagHasher(BaseEstimator, TransformerMixin):
    """WordBatch with a frozen dictionary and a WordBag extractor, then the author's column cut."""

    def __init__(
        self,
        hash_ngrams: int = 2,
        hash_ngrams_weights: tuple[float, ...] = (1.0, 1.0),
        norm: str | None = "l2",
        tf: Any = 1.0,
        hash_size: int = 2**28,
        more_than: int = 1,
    ) -> None:
        self.hash_ngrams = hash_ngrams
        self.hash_ngrams_weights = hash_ngrams_weights
        self.norm = norm
        self.tf = tf
        self.hash_size = hash_size
        self.more_than = more_than

    def _hashed(self, texts: pd.Series) -> Any:
        config = {
            "hash_ngrams": self.hash_ngrams,
            "hash_ngrams_weights": list(self.hash_ngrams_weights),
            "hash_size": self.hash_size,
            "norm": self.norm,
            "tf": self.tf,
            "idf": None,
        }
        wb = wordbatch.WordBatch(
            normalize_text, extractor=(WordBag, config), procs=1, method="serial", verbose=0
        )
        wb.dictionary_freeze = True
        return wb.fit_transform(pd.Series(texts).astype(object))

    def fit(self, X: pd.Series, y: Any = None) -> "WordBagHasher":
        self.fit_transform(X)
        return self

    def fit_transform(self, X: pd.Series, y: Any = None, **fit_params: Any) -> Any:
        hashed = self._hashed(X)
        self.mask_ = _frequent_columns(hashed, self.more_than)
        return hashed[:, self.mask_]

    def transform(self, X: pd.Series) -> Any:
        return self._hashed(X)[:, self.mask_]


class FrequentColumns(BaseEstimator, TransformerMixin):
    """Columns stored in more than `more_than` rows of what it is fitted on."""

    def __init__(self, more_than: int = 1) -> None:
        self.more_than = more_than

    def fit(self, X: Any, y: Any = None) -> "FrequentColumns":
        self.mask_ = _frequent_columns(X, self.more_than)
        return self

    def transform(self, X: Any) -> Any:
        return ssp.csr_matrix(X)[:, self.mask_]


class FTRLRegressor(RegressorMixin, BaseEstimator):
    def __init__(
        self,
        alpha: float = 0.1,
        beta: float = 1.0,
        L1: float = 1.0,
        L2: float = 1.0,
        iters: int = 1,
        threads: int = 1,
    ) -> None:
        self.alpha = alpha
        self.beta = beta
        self.L1 = L1
        self.L2 = L2
        self.iters = iters
        self.threads = threads

    def fit(self, X: Any, y: Any) -> "FTRLRegressor":
        self.model_ = FTRL(
            alpha=self.alpha, beta=self.beta, L1=self.L1, L2=self.L2, D=X.shape[1],
            iters=self.iters, inv_link="identity", threads=self.threads,
        )
        self.model_.fit(ssp.csr_matrix(X), np.asarray(y, dtype=np.float64))
        return self

    def predict(self, X: Any) -> np.ndarray:
        return np.asarray(self.model_.predict(ssp.csr_matrix(X)))


class FMFTRLRegressor(RegressorMixin, BaseEstimator):
    def __init__(
        self,
        alpha: float = 0.1,
        beta: float = 1.0,
        L1: float = 1.0,
        L2: float = 1.0,
        alpha_fm: float = 0.1,
        L2_fm: float = 0.0,
        init_fm: float = 0.01,
        D_fm: int = 20,
        e_noise: float = 0.0001,
        iters: int = 1,
        threads: int = 1,
        random_state: int = 0,
    ) -> None:
        self.alpha = alpha
        self.beta = beta
        self.L1 = L1
        self.L2 = L2
        self.alpha_fm = alpha_fm
        self.L2_fm = L2_fm
        self.init_fm = init_fm
        self.D_fm = D_fm
        self.e_noise = e_noise
        self.iters = iters
        self.threads = threads
        self.random_state = random_state

    def fit(self, X: Any, y: Any) -> "FMFTRLRegressor":
        self.model_ = FM_FTRL(
            alpha=self.alpha, beta=self.beta, L1=self.L1, L2=self.L2, D=X.shape[1],
            alpha_fm=self.alpha_fm, L2_fm=self.L2_fm, init_fm=self.init_fm, D_fm=self.D_fm,
            e_noise=self.e_noise, iters=self.iters, inv_link="identity", threads=self.threads,
            seed=self.random_state,
        )
        self.model_.fit(ssp.csr_matrix(X), np.asarray(y, dtype=np.float64), seed=self.random_state)
        return self

    def predict(self, X: Any) -> np.ndarray:
        return np.asarray(self.model_.predict(ssp.csr_matrix(X)))


class LightGBMRegressor(RegressorMixin, BaseEstimator):
    """The author's lgb.train call, with the training set as its only watch set."""

    def __init__(
        self,
        learning_rate: float = 0.1,
        max_depth: int = -1,
        num_leaves: int = 31,
        bagging_fraction: float = 1.0,
        bagging_freq: int = 0,
        feature_fraction: float = 1.0,
        min_data_in_leaf: int = 20,
        max_bin: int = 255,
        num_boost_round: int = 100,
        stopping_rounds: int = 10,
        random_state: int = 0,
    ) -> None:
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.num_leaves = num_leaves
        self.bagging_fraction = bagging_fraction
        self.bagging_freq = bagging_freq
        self.feature_fraction = feature_fraction
        self.min_data_in_leaf = min_data_in_leaf
        self.max_bin = max_bin
        self.num_boost_round = num_boost_round
        self.stopping_rounds = stopping_rounds
        self.random_state = random_state

    def fit(self, X: Any, y: Any) -> "LightGBMRegressor":
        params = {
            "learning_rate": self.learning_rate,
            "application": "regression",
            "max_depth": self.max_depth,
            "num_leaves": self.num_leaves,
            "verbosity": -1,
            "metric": "RMSE",
            "data_random_seed": self.random_state + 1,
            "feature_fraction_seed": self.random_state + 2,
            "bagging_seed": self.random_state + 3,
            "bagging_fraction": self.bagging_fraction,
            "bagging_freq": self.bagging_freq,
            "feature_fraction": self.feature_fraction,
            "nthread": N_JOBS,
            "min_data_in_leaf": self.min_data_in_leaf,
            "max_bin": self.max_bin,
        }
        d_train = lgb.Dataset(X, label=y)
        self.booster_ = lgb.train(
            params,
            train_set=d_train,
            num_boost_round=self.num_boost_round,
            valid_sets=[d_train],
            callbacks=[lgb.early_stopping(self.stopping_rounds, verbose=False)],
        )
        return self

    def predict(self, X: Any) -> np.ndarray:
        return np.asarray(self.booster_.predict(X))


class Blend(RegressorMixin, BaseEstimator):
    """0.2·FTRL + 0.3·LightGBM on the frequent columns + 0.5·FM_FTRL (l. 252).

    The LightGBM column filter counts rows in `reference` when given (every row, as the
    author's l. 225), otherwise in the rows the blend is fitted on.
    """

    def __init__(
        self,
        ftrl: Any = None,
        fm_ftrl: Any = None,
        lgbm: Any = None,
        lgbm_more_than: int = 100,
        weights: tuple[float, float, float] = (0.2, 0.5, 0.3),
    ) -> None:
        self.ftrl = ftrl
        self.fm_ftrl = fm_ftrl
        self.lgbm = lgbm
        self.lgbm_more_than = lgbm_more_than
        self.weights = weights

    def fit(self, X: Any, y: Any, reference: Any = None) -> "Blend":
        X = ssp.csr_matrix(X)
        self.ftrl_ = clone(self.ftrl).fit(X, y)
        self.fm_ftrl_ = clone(self.fm_ftrl).fit(X, y)
        self.columns_ = FrequentColumns(self.lgbm_more_than).fit(X if reference is None else reference)
        self.lgbm_ = clone(self.lgbm).fit(self.columns_.transform(X), y)
        return self

    def predict(self, X: Any) -> np.ndarray:
        X = ssp.csr_matrix(X)
        w_ftrl, w_fm, w_lgbm = self.weights
        return (
            self.ftrl_.predict(X) * w_ftrl
            + self.lgbm_.predict(self.columns_.transform(X)) * w_lgbm
            + self.fm_ftrl_.predict(X) * w_fm
        )


def load_frame(data_dir: Path) -> pd.DataFrame:
    _ensure_stopwords(data_dir)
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
            # pd.get_dummies keeps the untouched shipping column before the dummies.
            ("shipping", "passthrough", ["shipping"]),
            ("condition", OneHotEncoder(handle_unknown="ignore"), ["item_condition_id"]),
            (
                "description",
                WordBagHasher(hash_ngrams_weights=(1.0, 1.0), norm="l2", tf=1.0, hash_size=2**28),
                "item_description",
            ),
            ("brand", OneHotEncoder(handle_unknown="ignore"), ["brand_name"]),
            ("category1", CountVectorizer(), "general_cat"),
            ("category2", CountVectorizer(), "subcat_1"),
            ("category3", CountVectorizer(), "subcat_2"),
            (
                "name",
                WordBagHasher(hash_ngrams_weights=(1.5, 1.0), norm=None, tf="binary", hash_size=2**29),
                "name",
            ),
        ],
        sparse_threshold=1.0,
    )
    blend = Blend(
        ftrl=FTRLRegressor(alpha=0.01, beta=0.1, L1=0.00001, L2=1.0, iters=50, threads=1),
        fm_ftrl=FMFTRLRegressor(
            alpha=0.01, beta=0.01, L1=0.00001, L2=0.1, alpha_fm=0.01, L2_fm=0.0, init_fm=0.01,
            D_fm=200, e_noise=0.0001, iters=15, threads=4,
        ),
        lgbm=LightGBMRegressor(
            learning_rate=0.6, max_depth=4, num_leaves=31, bagging_fraction=0.6, bagging_freq=5,
            feature_fraction=0.6, min_data_in_leaf=100, max_bin=31, num_boost_round=6000,
            stopping_rounds=1000,
        ),
    )
    return Pipeline(
        [
            ("prepare", Prepare()),
            ("features", features),
            ("frequent", FrequentColumns(more_than=1)),
            ("model", blend),
        ]
    )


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
    features = ssp.csr_matrix(prepare.fit_transform(every_row))
    n_train, n_test = len(train), int(test.sum())
    model.fit(features[:n_train], np.log1p(train[TARGET]), reference=features)
    prices = np.expm1(model.predict(features[-n_test:]))
    return RunResult(rmsle(frame.loc[test, TARGET], prices), frame.index[test].to_numpy(), prices)
