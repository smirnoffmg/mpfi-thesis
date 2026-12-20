"""CES adapter: Kaggle kernel infinitewing/lightgbm-example (E70, 04.11.2026).

mercari-price-suggestion-challenge: the price of a listing. The kernel's script
re-expressed as a scikit-learn Pipeline; the script itself is not executed. Line
numbers are those of original/lightgbm-example.py.

  split    — category_name split at "/" into category_1..3, "" where a level is missing
             or the name is (l. 19–30, 80–86).
  codes    — category_name, brand_name and the three levels coded 1..k over the union of
             the values of the training rows and the test rows, missing value included
             (l. 64–79, 88–89).
  prices   — for category_name, brand_name, the three levels and item_condition_id the
             median, mean, max and min price of the training rows by value, merged in and
             cast to int16; a value without a price gets the training median (median),
             the training mean (mean) or -1 (max, min) (l. 15–16, 32–61, 91–93).
  text     — for name and item_description: word count, upper-case count, letter count
             (the author's count_numbers counts letters), length and the three ratios of
             length to them (l. 96–119).
  drop     — the id, the price and the text columns leave the features (l. 17, 131, 171).
  model    — log(price + 1) (l. 128); four LightGBM boosters (lr 0.25, regression, depth
             10, 256 leaves, max_bin 8192, the five code columns categorical, up to 240
             rounds, stopping after 20 on RMSE of a 10 % split with random_state 0, 1, 2,
             3 of the training rows) (l. 133–157); the prediction is the mean of
             exp(pred) - 1 over the four, negative prices set to 0.01 (l. 169–178).

The author codes the categories over train and test together (l. 65–67); `run` fits the
steps before the model on the training part and the holdout's features together, the
training part first, and the price statistics on the training rows only (the holdout
carries no price). The order in which the author numbers the categories is that of a
Python set of strings, which changes with the interpreter's hash seed; here it is the
order of first appearance, so that a run repeats; the two E71 runs of the original, each in
a process of its own hash seed, gave the same predictions (check.json). The splits the author
stops on keep his seeds (0–3); the run's model seed goes to LightGBM's seed and
data_random_seed (the author sets none, so LightGBM's defaults, data_random_seed 1).
Early stopping uses the current callback API; max_bin and the categorical columns go to
the Dataset, where LightGBM 4 takes them.
Not carried over: the timing prints, the feature-importance plots (l. 158–160) and the
submission file (l. 180–182).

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
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "infinitewing/lightgbm-example"
COMPETITION = "mercari-price-suggestion-challenge"
TASK = "regression"
TARGET = "price"
METRIC = "rmsle"
MSS_COLUMNS = ("name", "category_name", "brand_name")  # 20.10/4
# The LightGBM settings live inside the wrapper; mpfi moves them by name (PPS).
MODEL_PARAMS = ("max_depth", "num_leaves")
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))
ID = "train_id"
CODED = ("category_name", "brand_name", "category_1", "category_2", "category_3")
PRICED = (*CODED, "item_condition_id")
STATS = ("median", "mean", "max", "min")
TEXTS = ("name", "item_description")
EXCLUDE = ["name", "category_name", "brand_name", "item_description",
           "category_1", "category_2", "category_3"]


def _category_detail(x: Any, i: int) -> Any:
    try:
        return x.split('/')[i]
    except Exception:
        return ''


class SplitCategory(BaseEstimator, TransformerMixin):
    def fit(self, X: pd.DataFrame, y: Any = None) -> "SplitCategory":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = X.copy()
        for i in range(3):
            out[f"category_{i + 1}"] = out["category_name"].apply(lambda x, i=i: _category_detail(x, i))
        return out


def _left_merge(X: pd.DataFrame, table: pd.DataFrame, col: str) -> pd.DataFrame:
    return pd.merge(X.reset_index(drop=True), table, how="left", on=col).set_axis(X.index)


class CategoryCodes(BaseEstimator, TransformerMixin):
    def fit(self, X: pd.DataFrame, y: Any = None) -> "CategoryCodes":
        self.tables_ = {
            col: pd.DataFrame({col: values, f"{col}_cat": np.arange(1, len(values) + 1)})
            for col in CODED
            for values in [pd.unique(X[col])]
        }
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = X
        for col, table in self.tables_.items():
            out = _left_merge(out, table, col)
            out[f"{col}_cat"] = out[f"{col}_cat"].fillna(-1)
        return out


class PriceStats(BaseEstimator, TransformerMixin):
    """Price statistics by value from the rows that carry a price (the training rows)."""

    def fit(self, X: pd.DataFrame, y: Any) -> "PriceStats":
        priced = X.assign(price=np.asarray(y, dtype=float)).loc[lambda d: d["price"].notna()]
        self.median_ = priced["price"].median()
        self.mean_ = priced["price"].mean()
        self.tables_ = {}
        for col in PRICED:
            for kind in STATS:
                values = getattr(priced.groupby(col)["price"], kind)().to_dict()
                self.tables_[(col, kind)] = pd.DataFrame(
                    {col: list(values.keys()), f"{col}_{kind}_price": list(values.values())}
                )
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = X
        for (col, kind), table in self.tables_.items():
            na_value = {"median": self.median_, "mean": self.mean_}.get(kind, -1)
            name = f"{col}_{kind}_price"
            out = _left_merge(out, table, col)
            out[name] = out[name].fillna(na_value).astype(np.int16)
        return out


def _count_words(key: Any) -> int:
    return len(str(key).split())


def _count_numbers(key: Any) -> int:
    return sum(c.isalpha() for c in str(key))


def _count_upper(key: Any) -> int:
    return sum(c.isupper() for c in str(key))


class TextCounts(BaseEstimator, TransformerMixin):
    def fit(self, X: pd.DataFrame, y: Any = None) -> "TextCounts":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = X.copy()
        for c in TEXTS:
            out[c + '_c_words'] = out[c].apply(_count_words)
            out[c + '_c_upper'] = out[c].apply(_count_upper)
            out[c + '_c_numbers'] = out[c].apply(_count_numbers)
            out[c + '_len'] = out[c].str.len()
            out[c + '_mean_len_words'] = out[c + '_len'] / out[c + '_c_words']
            out[c + '_mean_upper'] = out[c + '_len'] / out[c + '_c_upper']
            out[c + '_mean_numbers'] = out[c + '_len'] / out[c + '_c_numbers']
        return out


class DropColumns(BaseEstimator, TransformerMixin):
    def fit(self, X: pd.DataFrame, y: Any = None) -> "DropColumns":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return X.drop(columns=[ID, *EXCLUDE], errors="ignore")


class FourSplitLightGBM(RegressorMixin, BaseEstimator):
    """l. 128–178: four boosters, each stopping early on its own 10 % split; mean price."""

    def __init__(self, learning_rate: float = 0.25, max_depth: int = 10, num_leaves: int = 256,
                 max_bin: int = 8192, num_boost_round: int = 240, stopping_rounds: int = 20,
                 n_models: int = 4, random_state: int = 1) -> None:
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.num_leaves = num_leaves
        self.max_bin = max_bin
        self.num_boost_round = num_boost_round
        self.stopping_rounds = stopping_rounds
        self.n_models = n_models
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y: Any) -> "FourSplitLightGBM":
        target = np.log(np.asarray(y, dtype=float) + 1)
        cat_features = [c for c in X.columns if '_cat' in c]
        params = {
            'learning_rate': self.learning_rate,
            'application': 'regression',
            'max_depth': self.max_depth,
            'num_leaves': self.num_leaves,
            'verbosity': -1,
            'metric': 'RMSE',
            'seed': self.random_state,
            'data_random_seed': self.random_state,
            'num_threads': N_JOBS,
        }
        self.boosters_ = []
        for i in range(self.n_models):
            train_X, valid_X, train_y, valid_y = train_test_split(X, target, test_size=0.1, random_state=i)
            d_train = lgb.Dataset(train_X, label=train_y, params={'max_bin': self.max_bin},
                                  categorical_feature=cat_features)
            d_valid = lgb.Dataset(valid_X, label=valid_y, params={'max_bin': self.max_bin},
                                  categorical_feature=cat_features)
            self.boosters_.append(lgb.train(
                params, train_set=d_train, num_boost_round=self.num_boost_round,
                valid_sets=[d_train, d_valid],
                callbacks=[lgb.early_stopping(self.stopping_rounds, verbose=False)],
            ))
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        preds = np.mean([np.exp(b.predict(X)) - 1 for b in self.boosters_], axis=0)
        preds[preds < 0] = 0.01
        return preds


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    return Pipeline([
        ("split", SplitCategory()),
        ("codes", CategoryCodes()),
        ("prices", PriceStats()),
        ("text", TextCounts()),
        ("drop", DropColumns()),
        ("model", FourSplitLightGBM()),
    ])


def rmsle(y: Any, y0: Any) -> float:
    return float(np.sqrt(np.mean(np.power(np.log1p(y) - np.log1p(y0), 2))))


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    train, held = frame.loc[~test], frame.loc[test]
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    prepare, model = pipeline[:-1], pipeline.steps[-1][1]
    every_row = pd.concat([train, held])
    prices = pd.concat([train[TARGET], pd.Series(np.nan, index=held.index)])
    features = prepare.fit_transform(every_row.drop(columns=[TARGET]), prices)
    model.fit(features.iloc[:len(train)], train[TARGET])
    predicted = model.predict(features.iloc[len(train):])
    return RunResult(rmsle(held[TARGET], predicted), held.index.to_numpy(), predicted)
