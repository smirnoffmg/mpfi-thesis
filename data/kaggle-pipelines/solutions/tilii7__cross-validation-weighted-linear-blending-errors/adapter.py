"""CES adapter: Kaggle kernel tilii7/cross-validation-weighted-linear-blending-errors (E70, 05.11.2026).

mercari-price-suggestion-challenge: the price of a listing. The notebook's blend
re-expressed as a scikit-learn Pipeline; the notebook is not executed. Cell numbers are
those of cross-validation-weighted-linear-blending-errors.ipynb.

  prepare  — category_name gaps "Other", brand_name gaps "unknown", brands outside the
             2500 most frequent "Other", item_description gaps "None" (cell 1).
  features — shipping and one-hot item_condition_id (pd.get_dummies, shipping first),
             TF-IDF of the description, 1–3-grams, English stop words, at most 50 000
             terms, one-hot brand (LabelBinarizer), word counts of category_name, word
             counts of the name with min_df 10, stacked in the author's order (cell 1).
  model    — log1p(price) (cell 1); 3-fold KFold without shuffling (cell 3), in each fold
             SGDRegressor (squared_epsilon_insensitive, l2, alpha 1e-10, invscaling,
             max_iter 200, tol 1e-5, epsilon 1e-4, no intercept), Ridge (alpha 4.75, sag,
             no intercept, max_iter 1000) and LightGBM (gbdt, lr 0.75, depth 7, 40 leaves,
             min_data_in_leaf 80, bagging 0.94 every round, feature_fraction 0.7,
             min_child_weight 17, max_bin 4095, up to 1800 rounds, stopping after 100 on
             the fold's validation rows); out-of-fold predictions of the three models and
             the fold-mean of their test predictions (cell 3); blend weights in [-1, 1]
             by L-BFGS-B on the out-of-fold RMSE, best of 20 uniform random starts
             (cell 5); the weighted sum of the test predictions back through expm1
             (cells 5, 9: submission_blend).

The author fits the prepare step and the vectorizers on every row he has, training
rows and test rows together (cell 1), and so does `run`: the steps before the model are
fitted on the training part and the holdout's features together, training part first.
The author seeds every model with 1001; the run's model seed replaces it, and also
seeds the 20 random starts, which the author draws from numpy's unseeded global
generator (01.11 a). KFold keeps the author's positional folds (shuffle off; his
random_state=1001 had no effect and is refused by today's scikit-learn). Every feature
block is a CSR matrix, as the author's: scipy then keeps each row's terms in the
vectorizers' order, the matrix is bitwise the author's, and SGD sums in that order
(the E71 check found a dense shipping block sorting the terms). LightGBM 4 takes
max_bin in the Dataset params and early stopping as a callback; it predicts with the
best iteration, as the author's booster.predict does today.

Not transferred: the timer printouts, the per-fold and out-of-fold scores (printed
only), the plots of cell 7, the out-of-fold files and the three single-model
submissions of cell 9 (21.10/1: the last submission, the blend, is carried over).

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
from scipy import sparse
from scipy.optimize import minimize
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import Ridge, SGDRegressor
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "tilii7/cross-validation-weighted-linear-blending-errors"
COMPETITION = "mercari-price-suggestion-challenge"
TASK = "regression"
TARGET = "price"
METRIC = "rmsle"
MSS_COLUMNS = ("name", "category_name", "brand_name")  # 20.10/4
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))
NUM_BRANDS = 2500
NAME_MIN_DF = 10
MAX_FEAT_DESCP = 50000
LGB_PARAMS = {
    "boosting": "gbdt",
    "max_depth": 7,
    "min_data_in_leaf": 80,
    "num_leaves": 40,
    "learning_rate": 0.75,
    "objective": "regression",
    "metric": "rmse",
    "bagging_freq": 1,
    "subsample": 0.94,
    "colsample_bytree": 0.7,
    "min_child_weight": 17,
    "is_unbalance": False,
    "verbose": -1,
}


class Prepare(BaseEstimator, TransformerMixin):
    def __init__(self, num_brands: int = NUM_BRANDS) -> None:
        self.num_brands = num_brands

    @staticmethod
    def _filled(X: pd.DataFrame) -> pd.DataFrame:
        out = X.copy()
        out["category_name"] = out["category_name"].fillna("Other").astype("category")
        out["brand_name"] = out["brand_name"].fillna("unknown")
        out["item_description"] = out["item_description"].fillna("None")
        return out

    def fit(self, X: pd.DataFrame, y: Any = None) -> "Prepare":
        self.brands_ = self._filled(X)["brand_name"].value_counts().index[: self.num_brands]
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = self._filled(X)
        out.loc[~out["brand_name"].isin(self.brands_), "brand_name"] = "Other"
        out["item_condition_id"] = out["item_condition_id"].astype("category")
        out["brand_name"] = out["brand_name"].astype("category")
        return out


class EarlyStoppedLightGBM(RegressorMixin, BaseEstimator):
    """The author's lgb.train call: stopping on the fold's validation rows."""

    def __init__(self, num_boost_round: int = 1800, stopping_rounds: int = 100,
                 max_bin: int = 4095, random_state: int = 0) -> None:
        self.num_boost_round = num_boost_round
        self.stopping_rounds = stopping_rounds
        self.max_bin = max_bin
        self.random_state = random_state

    def fit(self, X: Any, y: Any, X_val: Any, y_val: Any) -> "EarlyStoppedLightGBM":
        params = {**LGB_PARAMS, "nthread": N_JOBS, "seed": self.random_state}
        dtrain = lgb.Dataset(X, label=y, params={"max_bin": self.max_bin})
        dval = lgb.Dataset(X_val, label=y_val, params={"max_bin": self.max_bin})
        self.booster_ = lgb.train(
            params,
            train_set=dtrain,
            num_boost_round=self.num_boost_round,
            valid_sets=[dtrain, dval],
            valid_names=["train", "val"],
            callbacks=[lgb.early_stopping(self.stopping_rounds, verbose=False)],
        )
        return self

    def predict(self, X: Any) -> np.ndarray:
        return np.asarray(self.booster_.predict(X))


class CVBlend(RegressorMixin, BaseEstimator):
    """Cells 3 and 5: three models per fold, weights fitted on their out-of-fold predictions."""

    def __init__(self, sgd: Any = None, ridge: Any = None, lgbm: Any = None, folds: int = 3,
                 n_starts: int = 20, random_state: int = 0) -> None:
        self.sgd = sgd
        self.ridge = ridge
        self.lgbm = lgbm
        self.folds = folds
        self.n_starts = n_starts
        self.random_state = random_state

    def fit(self, X: Any, y: Any) -> "CVBlend":
        y = np.asarray(y, dtype=float)
        oof = np.zeros((3, X.shape[0]))
        self.models_: list[list[Any]] = []
        for train_index, val_index in KFold(n_splits=self.folds).split(X, y):
            Xtrain, Xval = X[train_index], X[val_index]
            ytrain, yval = y[train_index], y[val_index]
            sgd = clone(self.sgd).fit(Xtrain, ytrain)
            ridge = clone(self.ridge).fit(Xtrain, ytrain)
            lgbm = clone(self.lgbm).fit(Xtrain, ytrain, Xval, yval)
            fold = [sgd, ridge, lgbm]
            for k, model in enumerate(fold):
                oof[k, val_index] = model.predict(Xval)
            self.models_.append(fold)

        def rmse(weights: np.ndarray) -> float:
            prediction: Any = 0
            for weight, column in zip(weights, oof):
                prediction += weight * column
            return float(np.sqrt(mean_squared_error(y, prediction)))

        rng = np.random.RandomState(self.random_state)
        results = []
        for _ in range(self.n_starts):
            start = rng.uniform(size=len(oof))
            res = minimize(rmse, start, method="L-BFGS-B", bounds=[(-1, 1)] * len(oof),
                           options={"disp": False, "maxiter": 100000})
            results.append((res["fun"], res["x"]))
        self.weights_ = results[int(np.argmin([r[0] for r in results]))][1]
        return self

    def predict(self, X: Any) -> np.ndarray:
        prediction = np.zeros(X.shape[0])
        for k in range(3):
            total: Any = None
            for fold in self.models_:
                y_pred = fold[k].predict(X)
                total = y_pred if total is None else total + y_pred
            prediction += total / self.folds * self.weights_[k]
        return prediction


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def _as_csr(X: Any) -> Any:
    return sparse.csr_matrix(np.asarray(X, dtype=float))


def build_pipeline() -> Pipeline:
    features = ColumnTransformer(
        [
            # pd.get_dummies keeps the untouched shipping column before the dummies. Every
            # block is CSR, as the author's: scipy then stacks the rows in the vectorizers'
            # own term order; a dense block sorts it, and SGD sums in that order.
            ("shipping", FunctionTransformer(_as_csr), ["shipping"]),
            ("condition", OneHotEncoder(handle_unknown="ignore"), ["item_condition_id"]),
            (
                "description",
                TfidfVectorizer(max_features=MAX_FEAT_DESCP, ngram_range=(1, 3), stop_words="english"),
                "item_description",
            ),
            ("brand", OneHotEncoder(handle_unknown="ignore"), ["brand_name"]),
            ("category", CountVectorizer(), "category_name"),
            ("name", CountVectorizer(min_df=NAME_MIN_DF), "name"),
        ],
        sparse_threshold=1.0,
    )
    blend = CVBlend(
        sgd=SGDRegressor(penalty="l2", loss="squared_epsilon_insensitive", max_iter=200,
                         tol=0.00001, epsilon=0.0001, learning_rate="invscaling",
                         fit_intercept=False, alpha=1e-10, l1_ratio=0.09, shuffle=True,
                         verbose=0, random_state=1001),
        ridge=Ridge(alpha=4.75, solver="sag", fit_intercept=False, random_state=1001,
                    max_iter=1000),
        lgbm=EarlyStoppedLightGBM(random_state=1001),
        random_state=1001,
    )
    return Pipeline([("prepare", Prepare()), ("features", features), ("model", blend)])


def rmsle(y: Any, y0: Any) -> float:
    return float(np.sqrt(np.mean(np.power(np.log1p(y) - np.log1p(y0), 2))))


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    train = frame.loc[~test]
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    every_row = pd.concat([train, frame.loc[test]]).drop(columns=[TARGET, "train_id"])
    prepare, model = pipeline[:-1], pipeline.steps[-1][1]
    # One fit_transform over every row, then slices, as the author does.
    features = prepare.fit_transform(every_row)
    n_train = len(train)
    model.fit(features[:n_train], np.log1p(train[TARGET].to_numpy()))
    prices = np.expm1(model.predict(features[n_train:]))
    return RunResult(rmsle(frame.loc[test, TARGET], prices), frame.index[test].to_numpy(), prices)
