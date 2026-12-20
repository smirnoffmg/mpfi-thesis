"""CES adapter: Kaggle kernel maheshdadhich/i-will-sell-everything-for-free-0-55 (E70, 05.11.2026).

mercari-price-suggestion-challenge: the price of a listing. The notebook's XGBoost model
re-expressed as a scikit-learn Pipeline; the notebook is not executed. Cell numbers are
those of i-will-sell-everything-for-free-0-55.ipynb.

  features — category_name split at "/" into three levels; a missing category or one with
             more or fewer than three levels gives three NaN (cell 11); each level numbered
             over the training part's and the holdout's values together (cells 13–14);
             category and brand present as 0/1 (cells 16, 18); brand numbered over the
             training part's brands, a brand it has not seen NaN (cell 20); description
             present unless "No description yet" (cell 22); rows without a description or
             a name dropped (cells 23, 26, 28); TF-IDF of unigrams with English stop words
             fitted on the description of both parts, 40-component arpack TruncatedSVD fitted
             on the same matrix, each part transformed apart (cell 25); the same for the name
             (cell 29); gaps filled with 0 (cell 32). The SVD frames are joined on a fresh
             0..n-1 index (cells 25, 29), so a dropped row shifts the components of the rows
             after it and adds rows without a price or test_id; kept as written (the shared
             frame has no missing description or name, so nothing shifts on it).
  model    — log(price + 1) (cell 34); xgb.train with the author's parameters (min_child_weight
             20, eta 0.05, colsample_bytree 0.5, max_depth 15, subsample 0.9, lambda 2,
             reg:linear, 80 rounds, early stopping after 20 on rmse) on 80 % of the rows,
             stopping on the other 20 % (train_test_split, random_state 1987, kept) (cell 35);
             the booster's prediction of the holdout back through exp − 1 (cells 36, 38). The
             features are the author's list: every column but those of cell 33.

Not transferred: plots (cells 5, 7, 9, 37), prints, the submission file (cell 38).

Seeds: the arpack SVD starts from numpy's global generator, unseeded by the author; it takes
the run's model seed (01.11 a). xgboost's library default seed 0 is replaced by the run seed.
The category levels are numbered in first-appearance order instead of the order of
list(set(keys)), which follows the process's string hash seed (01.11 a); the E71 original
carries the same order.

Behaviour on today's libraries (20.10/7), the same as the E71 check gives the original:
strings are object columns, as pandas read them in 2017 (pandas 3 refuses the 0 that cell 32
writes into string columns); 'silent' (removed from xgboost) is not passed; nthread is
CES_N_JOBS.

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric RMSLE,
predictions are prices. A row the shifted join adds has id -1.

Data: the competition's training frame as check-data built it (E65), cached as
<data_dir>/frame.parquet on first load.
"""

import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "maheshdadhich/i-will-sell-everything-for-free-0-55"
COMPETITION = "mercari-price-suggestion-challenge"
TASK = "regression"
TARGET = "price"
METRIC = "rmsle"
MSS_COLUMNS = ("name", "category_name", "brand_name")  # 20.10/4
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))
N_COMP = 40
VALID_SEED = 1987
FEATURES = (
    ["item_condition_id", "shipping", "cat_1_label", "cat_2_label", "cat_3_lable", "if_cat",
     "if_brand", "brand_label", "is_description"]
    + [f"svd_item_{i}" for i in range(N_COMP)]
    + [f"svd_name_{i}" for i in range(N_COMP)]
)
XGB_PARAMS = {'min_child_weight': 20, 'eta': 0.05, 'colsample_bytree': 0.5, 'max_depth': 15,
              'subsample': 0.9, 'lambda': 2.0, 'booster': 'gbtree',
              'eval_metric': 'rmse', 'objective': 'reg:linear'}


def _cat_split(row: Any) -> tuple[Any, Any, Any]:
    try:
        txt1, txt2, txt3 = row.split('/')
        return txt1, txt2, txt3
    except Exception:
        return np.nan, np.nan, np.nan


def _present(row: Any) -> int:
    return 1 if row == row else 0


def _first_seen(keys: list[Any]) -> dict[Any, int]:
    # The author numbers list(set(keys)), an order that follows the string hash seed of the
    # process; first appearance keeps the same keys and makes the codes reproducible (01.11 a).
    keys = list(dict.fromkeys(keys))
    return dict(zip(keys, range(len(keys))))


def _complete(train_df: pd.DataFrame, test_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Cells 23, 26 and 28: rows without a description or a name are dropped."""
    train_df = train_df.loc[train_df.item_description == train_df.item_description]
    test_df = test_df.loc[test_df.item_description == test_df.item_description]
    train_df = train_df.loc[train_df.name == train_df.name]
    test_df = test_df.loc[test_df.name == test_df.name]
    return train_df, test_df


class AuthorFeatures(BaseEstimator, TransformerMixin):
    """Cells 11–32 over the training part (the first `first_part` rows) and the holdout."""

    def __init__(self, first_part: int = 0, random_state: int = 0) -> None:
        self.first_part = first_part
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorFeatures":
        return self

    def _svd(self, train_df: pd.DataFrame, test_df: pd.DataFrame, column: str,
             prefix: str) -> tuple[pd.DataFrame, pd.DataFrame]:
        tfidf_vec = TfidfVectorizer(stop_words='english', ngram_range=(1, 1))
        full_tfidf = tfidf_vec.fit_transform(train_df[column].values.tolist() + test_df[column].values.tolist())
        train_tfidf = tfidf_vec.transform(train_df[column].values.tolist())
        test_tfidf = tfidf_vec.transform(test_df[column].values.tolist())
        svd_obj = TruncatedSVD(n_components=N_COMP, algorithm='arpack', random_state=self.random_state)
        svd_obj.fit(full_tfidf)
        train_svd = pd.DataFrame(svd_obj.transform(train_tfidf))
        test_svd = pd.DataFrame(svd_obj.transform(test_tfidf))
        train_svd.columns = [prefix + str(i) for i in range(N_COMP)]
        test_svd.columns = [prefix + str(i) for i in range(N_COMP)]
        # The SVD frames carry a fresh 0..n-1 index and are joined on the index: after a
        # dropped row (cell 23) the components of the next rows shift by one; kept.
        return pd.concat([train_df, train_svd], axis=1), pd.concat([test_df, test_svd], axis=1)

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        # Strings as object columns, as the author's pandas read them: pandas 3 refuses the
        # integer 0 that cell 32 writes into its string columns (20.10/7, as in the E71 check).
        with pd.option_context("future.infer_string", False):
            return self._transform(X)

    def _transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.astype({c: object for c in X.columns if pd.api.types.is_string_dtype(X[c])})
        cut = self.first_part or len(X)
        train_df = X.iloc[:cut].drop(columns=["test_id"], errors="ignore").reset_index(drop=True)
        test_df = (X.iloc[cut:].drop(columns=["train_id", TARGET], errors="ignore")
                   .reset_index(drop=True))
        test_df = test_df[["test_id", *[c for c in test_df.columns if c != "test_id"]]]

        # cell 11
        train_df["cat_1"], train_df["cat_2"], train_df["cat_3"] = zip(*train_df.category_name.apply(_cat_split))
        test_df["cat_1"], test_df["cat_2"], test_df["cat_3"] = zip(*test_df.category_name.apply(_cat_split))
        # cell 13
        cat1_dict = _first_seen(train_df.cat_1.unique().tolist() + test_df.cat_1.unique().tolist())
        cat2_dict = _first_seen(train_df.cat_2.unique().tolist() + test_df.cat_2.unique().tolist())
        cat3_dict = _first_seen(train_df.cat_3.unique().tolist() + test_df.cat_3.unique().tolist())

        # cell 14
        def cat_lab(row: pd.Series) -> tuple[int, int, int]:
            return cat1_dict[row['cat_1']], cat2_dict[row['cat_2']], cat3_dict[row['cat_3']]

        for df in (train_df, test_df):
            df["cat_1_label"], df["cat_2_label"], df["cat_3_lable"] = zip(*df.apply(cat_lab, axis=1))
        # cells 16, 18
        for df in (train_df, test_df):
            df['if_cat'] = df.category_name.apply(_present)
        for df in (train_df, test_df):
            df['if_brand'] = df.brand_name.apply(_present)
        # cell 20: brands of the training part only; a brand it has not seen becomes NaN
        brand_keys = train_df.brand_name.dropna().unique()
        brand_dict = dict(zip(brand_keys, range(len(brand_keys))))

        def brand_label(row: Any) -> Any:
            try:
                return brand_dict[row]
            except Exception:
                return np.nan

        for df in (train_df, test_df):
            df['brand_label'] = df.brand_name.apply(brand_label)
        # cell 22
        for df in (train_df, test_df):
            df['is_description'] = df.item_description.apply(lambda row: 0 if row == 'No description yet' else 1)
        # cells 23, 25, 26, 28, 29
        train_df, test_df = _complete(train_df, test_df)
        train_df, test_df = self._svd(train_df, test_df, 'item_description', 'svd_item_')
        train_df, test_df = _complete(train_df, test_df)
        train_df, test_df = _complete(train_df, test_df)
        train_df, test_df = self._svd(train_df, test_df, 'name', 'svd_name_')
        # Rows the shifted join adds have no test_id; they are predicted but match no holdout row.
        row = test_df['test_id'].where(test_df['test_id'].notna(), -1)
        # cell 32
        train_df = train_df.fillna(0)
        test_df = test_df.fillna(0)
        return pd.concat([train_df.assign(_part=0, _row=-1), test_df.assign(_part=1, _row=row)],
                         ignore_index=True)


class XGBPrice(RegressorMixin, BaseEstimator):
    """Cells 34–36: xgb.train on 80 % of the rows, early stopping on the other 20 %."""

    def __init__(self, num_boost_round: int = 80, early_stopping_rounds: int = 20,
                 random_state: int = 0) -> None:
        self.num_boost_round = num_boost_round
        self.early_stopping_rounds = early_stopping_rounds
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y: Any) -> "XGBPrice":
        Xtr, Xv, ytr, yv = train_test_split(X[FEATURES].values, y, test_size=0.2, random_state=VALID_SEED)
        dtrain = xgb.DMatrix(Xtr, label=ytr)
        dvalid = xgb.DMatrix(Xv, label=yv)
        params = {**XGB_PARAMS, 'nthread': N_JOBS, 'seed': self.random_state}
        self.booster_ = xgb.train(params, dtrain, self.num_boost_round, [(dtrain, 'train'), (dvalid, 'valid')],
                                  early_stopping_rounds=self.early_stopping_rounds, maximize=False,
                                  verbose_eval=False)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return np.asarray(self.booster_.predict(xgb.DMatrix(X[FEATURES].values)))


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    return Pipeline([("features", AuthorFeatures()), ("model", XGBPrice())])


def rmsle(y: Any, y0: Any) -> float:
    return float(np.sqrt(np.mean(np.power(np.log1p(np.asarray(y)) - np.log1p(np.clip(y0, 0, None)), 2))))


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    train = frame.loc[~test]
    # The competition's test file has test_id in place of train_id; it is no feature, so it
    # carries the frame's row label here.
    held = frame.loc[test].drop(columns=[TARGET, "train_id"]).assign(test_id=frame.index[test])
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    if "features" in pipeline.named_steps:
        pipeline.set_params(features__first_part=len(train))
    prepare, model = pipeline[:-1], pipeline.steps[-1][1]
    features = prepare.fit_transform(pd.concat([train, held], ignore_index=True))
    fit_rows = features.loc[features["_part"] == 0]
    held_rows = features.loc[features["_part"] == 1]
    model.fit(fit_rows, np.log(fit_rows[TARGET].to_numpy(dtype=float) + 1))
    prices = np.exp(model.predict(held_rows)) - 1
    ids = held_rows["_row"].to_numpy().astype(int)
    real = ids >= 0
    return RunResult(rmsle(frame.loc[ids[real], TARGET], prices[real]), ids, prices)
