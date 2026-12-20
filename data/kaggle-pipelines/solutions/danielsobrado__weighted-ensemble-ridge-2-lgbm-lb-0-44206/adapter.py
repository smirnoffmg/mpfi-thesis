"""CES adapter: Kaggle kernel danielsobrado/weighted-ensemble-ridge-2-lgbm-lb-0-44206 (E70, 06.11.2026).

mercari-price-suggestion-challenge: the price of a listing. The kernel's script
re-expressed as a scikit-learn Pipeline; the script itself is not executed. Line
numbers are those of weighted-ensemble-ridge-2-lgbm-lb-0-44206.py.

  features — the author's feature code, kept as written (`AuthorFeatures`):
             category_name split at "/" into three levels, zip(*) keeping the first
             three, a missing one "No Label" (l. 37–39, 85–87); gaps in the levels,
             brand and description become "missing" (l. 41–46); brands outside the
             4000 most frequent and level values outside the 1000 most frequent become
             "missing" (l. 49–57); levels and item_condition_id as categories (l. 60–64);
             word counts of the name, min_df 10 (l. 99–100); word counts of each level
             (l. 103–106); TF-IDF of the description, 1–3-grams, English stop words, at
             most 50 000 terms (l. 109–112); brand one-hot (l. 115–116); shipping and
             one-hot item_condition_id (l. 119–120); stacked in the author's order
             (l. 123).
  model    — log1p(price) (l. 77); 0.35·Ridge(alpha 0.05, tol 0.001, max_iter 100,
             solver auto) + 0.35·LightGBM(lr 0.5, depth 3, 60 leaves,
             bagging_fraction 0.5, max_bin 8192, up to 8000 rounds, stopping after 250
             on a 15 % split, split seed 144) + 0.3·LightGBM(lr 1, depth 3, 140 leaves,
             bagging_fraction 1, max_bin 8192, up to 8000 rounds, stopping after 250 on
             a 10 % split, split seed 101) (l. 129–182), back through expm1 (l. 184).

The author fits the feature code on every row he has, training and test rows together
(l. 78, 85–123), and so does `run`: the training part and the holdout's features are
transformed together in that order, the model is fitted on the training rows.

Behaviour on today's libraries (20.10/7), the same as the E71 check gives the original:
fillna on a column is assigned, since pandas 3 ignores inplace on a column (l. 42–46);
get_dummies builds a dense table turned to float (pandas 3 refuses the sparse one);
Ridge has no `normalize` (False was the default); LightGBM 4 takes max_bin in the
Dataset's params and early stopping as a callback, and predicts with the best iteration.
bagging_fraction without bagging_freq draws no bags.

Seeds: the splits the author stops on keep his seeds (144, 101). The model seeds follow
the offset mapping: LightGBM data_random_seed author's + s (1 + s, 2 + s), the seeds the
author leaves at the library default the default + s (feature_fraction_seed 2, bagging_seed
3, drop_seed 4, objective_seed 5, extra_seed 6), Ridge random_state 101 + s; seed 0 is the
author's run.

Not transferred: the unused imports (pyximport, joblib, SGDRegressor, cross_val_score),
`rmsle` (defined, never called; used here as the metric), timing prints, the submission
file.

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
RMSLE (the author's `rmsle`, l. 33–35), predictions are prices.

Data: the competition's training frame as check-data built it (E65), cached as
<data_dir>/frame.parquet on first load.
"""

import os
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelBinarizer

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "danielsobrado/weighted-ensemble-ridge-2-lgbm-lb-0-44206"
COMPETITION = "mercari-price-suggestion-challenge"
TASK = "regression"
TARGET = "price"
METRIC = "rmsle"
MSS_COLUMNS = ("name", "category_name", "brand_name")  # 20.10/4
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))
NUM_BRANDS = 4000
NUM_CATEGORIES = 1000
NAME_MIN_DF = 10
MAX_FEATURES_ITEM_DESCRIPTION = 50000
# LightGBM's default seeds, which the author leaves alone; the run's seed is added to them.
LGB_DEFAULT_SEEDS = {
    "feature_fraction_seed": 2,
    "bagging_seed": 3,
    "drop_seed": 4,
    "objective_seed": 5,
    "extra_seed": 6,
}


def split_cat(text: Any) -> Any:
    try:
        return text.split("/")
    except Exception:
        return ("No Label", "No Label", "No Label")


def handle_missing_inplace(dataset: pd.DataFrame) -> None:
    for column in ("general_cat", "subcat_1", "subcat_2", "brand_name", "item_description"):
        dataset[column] = dataset[column].fillna(value="missing")


def cutting(dataset: pd.DataFrame) -> None:
    pop_brand = dataset['brand_name'].value_counts().loc[lambda x: x.index != 'missing'].index[:NUM_BRANDS]
    dataset.loc[~dataset['brand_name'].isin(pop_brand), 'brand_name'] = 'missing'
    pop_category1 = dataset['general_cat'].value_counts().loc[lambda x: x.index != 'missing'].index[:NUM_CATEGORIES]
    pop_category2 = dataset['subcat_1'].value_counts().loc[lambda x: x.index != 'missing'].index[:NUM_CATEGORIES]
    pop_category3 = dataset['subcat_2'].value_counts().loc[lambda x: x.index != 'missing'].index[:NUM_CATEGORIES]
    dataset.loc[~dataset['general_cat'].isin(pop_category1), 'general_cat'] = 'missing'
    dataset.loc[~dataset['subcat_1'].isin(pop_category2), 'subcat_1'] = 'missing'
    dataset.loc[~dataset['subcat_2'].isin(pop_category3), 'subcat_2'] = 'missing'


def to_categorical(dataset: pd.DataFrame) -> None:
    dataset['general_cat'] = dataset['general_cat'].astype('category')
    dataset['subcat_1'] = dataset['subcat_1'].astype('category')
    dataset['subcat_2'] = dataset['subcat_2'].astype('category')
    dataset['item_condition_id'] = dataset['item_condition_id'].astype('category')


class AuthorFeatures(BaseEstimator, TransformerMixin):
    """Lines 85–123 over every row given, in their order; nothing is learnt in fit."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorFeatures":
        return self

    def transform(self, X: pd.DataFrame) -> Any:
        merge = X.copy()
        merge['general_cat'], merge['subcat_1'], merge['subcat_2'] = \
            zip(*merge['category_name'].apply(lambda x: split_cat(x)))
        merge = merge.drop('category_name', axis=1)
        handle_missing_inplace(merge)
        cutting(merge)
        to_categorical(merge)
        X_name = CountVectorizer(min_df=NAME_MIN_DF).fit_transform(merge['name'])
        cv = CountVectorizer()
        X_category1 = cv.fit_transform(merge['general_cat'])
        X_category2 = cv.fit_transform(merge['subcat_1'])
        X_category3 = cv.fit_transform(merge['subcat_2'])
        tv = TfidfVectorizer(max_features=MAX_FEATURES_ITEM_DESCRIPTION,
                             ngram_range=(1, 3), stop_words='english')
        X_description = tv.fit_transform(merge['item_description'])
        X_brand = LabelBinarizer(sparse_output=True).fit_transform(merge['brand_name'])
        X_dummies = csr_matrix(pd.get_dummies(merge[['item_condition_id', 'shipping']],
                                              sparse=False).values.astype(float))
        return hstack((X_dummies, X_description, X_brand, X_category1, X_category2,
                       X_category3, X_name)).tocsr()


class EarlyStoppedLightGBM(RegressorMixin, BaseEstimator):
    """The author's lgb.train call: stopping on a split of the rows it is given."""

    def __init__(
        self,
        learning_rate: float = 0.1,
        max_depth: int = -1,
        num_leaves: int = 31,
        bagging_fraction: float = 1.0,
        max_bin: int = 255,
        num_boost_round: int = 100,
        stopping_rounds: int = 10,
        valid_size: float = 0.1,
        valid_seed: int = 0,
        data_random_seed: int = 1,
        random_state: int = 0,
    ) -> None:
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.num_leaves = num_leaves
        self.bagging_fraction = bagging_fraction
        self.max_bin = max_bin
        self.num_boost_round = num_boost_round
        self.stopping_rounds = stopping_rounds
        self.valid_size = valid_size
        self.valid_seed = valid_seed
        self.data_random_seed = data_random_seed
        self.random_state = random_state

    def fit(self, X: Any, y: Any) -> "EarlyStoppedLightGBM":
        X_fit, X_valid, y_fit, y_valid = train_test_split(
            X, y, test_size=self.valid_size, random_state=self.valid_seed
        )
        params = {
            "learning_rate": self.learning_rate,
            "application": "regression",
            "max_depth": self.max_depth,
            "num_leaves": self.num_leaves,
            "verbosity": -1,
            "metric": "RMSE",
            "data_random_seed": self.data_random_seed + self.random_state,
            **{k: v + self.random_state for k, v in LGB_DEFAULT_SEEDS.items()},
            "bagging_fraction": self.bagging_fraction,
            "nthread": N_JOBS,
            "deterministic": True,
        }
        fit_set = lgb.Dataset(X_fit, label=y_fit, params={"max_bin": self.max_bin})
        valid_set = lgb.Dataset(X_valid, label=y_valid, params={"max_bin": self.max_bin})
        self.booster_ = lgb.train(
            params,
            fit_set,
            num_boost_round=self.num_boost_round,
            valid_sets=[fit_set, valid_set],
            callbacks=[lgb.early_stopping(self.stopping_rounds, verbose=False)],
        )
        return self

    def predict(self, X: Any) -> np.ndarray:
        return np.asarray(self.booster_.predict(X, num_iteration=self.booster_.best_iteration))


class WeightedBlend(RegressorMixin, BaseEstimator):
    """Line 182: predsR*0.35 + predsL*0.35 + predsL2*0.3, summed in the author's order."""

    def __init__(self, estimators: list[tuple[str, Any]], weights: list[float]) -> None:
        self.estimators = estimators
        self.weights = weights

    def get_params(self, deep: bool = True) -> dict[str, Any]:
        params: dict[str, Any] = {"estimators": self.estimators, "weights": self.weights}
        if deep:
            for name, estimator in self.estimators:
                params[name] = estimator
                params.update({f"{name}__{k}": v for k, v in estimator.get_params(True).items()})
        return params

    def set_params(self, **params: Any) -> "WeightedBlend":
        named = dict(self.estimators)
        for key, value in params.items():
            if "__" in key:
                name, sub = key.split("__", 1)
                named[name].set_params(**{sub: value})
            else:
                setattr(self, key, value)
        return self

    def fit(self, X: Any, y: Any) -> "WeightedBlend":
        for _, estimator in self.estimators:
            estimator.fit(X, y)
        return self

    def predict(self, X: Any) -> np.ndarray:
        preds = None
        for (_, estimator), weight in zip(self.estimators, self.weights):
            part = estimator.predict(X) * weight
            preds = part if preds is None else preds + part
        return np.asarray(preds)


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    blend = WeightedBlend(
        [
            ("ridge", Ridge(alpha=.05, copy_X=True, fit_intercept=True, max_iter=100,
                            random_state=101, solver='auto', tol=0.001)),
            (
                "lgbm",
                EarlyStoppedLightGBM(
                    learning_rate=0.5, max_depth=3, num_leaves=60, bagging_fraction=0.5,
                    max_bin=8192, num_boost_round=8000, stopping_rounds=250, valid_size=0.15,
                    valid_seed=144, data_random_seed=1,
                ),
            ),
            (
                "lgbm2",
                EarlyStoppedLightGBM(
                    learning_rate=1, max_depth=3, num_leaves=140, bagging_fraction=1,
                    max_bin=8192, num_boost_round=8000, stopping_rounds=250, valid_size=0.1,
                    valid_seed=101, data_random_seed=2,
                ),
            ),
        ],
        weights=[0.35, 0.35, 0.3],
    )
    return Pipeline([("features", AuthorFeatures()), ("model", blend)])


def rmsle(y: Any, y0: Any) -> float:
    return float(np.sqrt(np.mean(np.power(np.log1p(y) - np.log1p(y0), 2))))


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    train, held = frame.loc[~test], frame.loc[test]
    pipeline.set_params(
        model__ridge__random_state=101 + model_seed,
        model__lgbm__random_state=model_seed,
        model__lgbm2__random_state=model_seed,
    )
    prepare, model = pipeline[:-1], pipeline.steps[-1][1]
    features = prepare.fit_transform(pd.concat([train, held]).drop(columns=[TARGET]))
    n_train = len(train)
    model.fit(features[:n_train], np.log1p(train[TARGET]))
    prices = np.expm1(model.predict(features[n_train:]))
    return RunResult(rmsle(held[TARGET], prices), held.index.to_numpy(), prices)
