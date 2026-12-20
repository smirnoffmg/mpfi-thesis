"""CES adapter: Kaggle kernel kinsiangchia/bnp-claim-mgmt-catb (E70, 03.11.2026).

bnp-paribas-cardif-claims-management: whether a claim can be accelerated. The notebook's
CatBoost model re-expressed as a scikit-learn Pipeline; the notebook is not executed.
Cell numbers are those of bnp-claim-mgmt-catb.ipynb.

  features — the author's feature code, kept as written and fitted on the training part:
             the 55 numeric columns (the target among them, then dropped) with the
             largest absolute correlation with the target, and every text column ordered
             by the absolute correlation of its category codes with the target (cells
             9–10, 12–15); numeric gaps take the training mean, text gaps 'NA' (cell 16);
             text columns joined in pairs (cells 18–19), v22 joined with every pair of the
             other text columns (cells 20–24), and v22 joined with every ten of the text
             columns left after dropping v110, v74, v3, v107, v71, v125 and v22 — 66
             eleven-way columns (cells 26–31). Every text column, joined ones included, is
             a CatBoost categorical feature (cell 33).
  model    — CatBoostClassifier (Logloss, learning_rate 0.03, 2400 iterations, l2_leaf_reg
             3, subsample 0.66, od_type Iter without an eval set, rsm 0.2, depth 6,
             border_count 128, random_seed 432013) on all training rows (cells 39, 42, 44).

The selection by correlation uses the training part's target only (02.11/c). The 2400
iterations come from the author's early stopping on a validation fifth of the full
Kaggle train (cells 39–41, commented out); they are kept as typed. The author leaves the
thread count to CatBoost; here CES_N_JOBS, as in the E71 run of the original. Text
columns and column names are object, as the author's pandas read them (20.10/7): pandas
3 hands `columns.values` out as an Arrow array, which CatBoost refuses as cat_features.

Not carried over: the data overview (cells 0, 4, 6, 8, 17, 29, 35, 36), leave-one-out
target encoding and XGBoost (cells 34, 46, 47, commented out), feature importance (cell
43), the summary of predictions (cell 48), the submission file (cells 50–52).

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
ROC AUC, predictions are labels at the training part's class share (20.10/5).
"""

import operator
import os
from itertools import combinations, product
from pathlib import Path
from typing import Any

import catboost as cat
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "kinsiangchia/bnp-claim-mgmt-catb"
COMPETITION = "bnp-paribas-cardif-claims-management"
TASK = "binary"
TARGET = "target"
METRIC = "roc_auc"
MSS_COLUMNS = ("v22", "v50", "v56")  # 20.10/4
# The CatBoost settings live inside the wrapper; mpfi moves them by name (PPS).
MODEL_PARAMS = ("depth", "l2_leaf_reg")
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))
DEL_LIST = ['v110', 'v74', 'v3', 'v107', 'v71', 'v125', 'v22']


def _as_object(X: pd.DataFrame) -> pd.DataFrame:
    """Text as object columns under object column names, as the author's pandas read them."""
    X = X.astype({c: object for c in X.columns if pd.api.types.is_string_dtype(X[c])})
    return X.set_axis(pd.Index(X.columns, dtype=object), axis=1)


class AuthorFeatures(BaseEstimator, TransformerMixin):
    """Cells 9–33: columns chosen on the training part, gaps filled, text columns joined."""

    def fit(self, X: pd.DataFrame, y: Any) -> "AuthorFeatures":
        train = _as_object(X).assign(target=np.asarray(y))
        numer = train.select_dtypes(include=['number']).columns
        corr_num = {}
        for col in numer:
            corr = train['target'].corr(train[col])
            if not np.isnan(corr):
                corr_num[col] = abs(corr)
        sort_num = sorted(corr_num.items(), key=operator.itemgetter(1), reverse=True)[:55]
        corr_num = {}
        for col in train.select_dtypes(exclude=['number']).columns:
            corr = train['target'].corr(train[col].astype('category').cat.codes)
            if not np.isnan(corr):
                corr_num[col] = abs(corr)
        sort_cat = sorted(corr_num.items(), key=operator.itemgetter(1), reverse=True)
        self.use_col_ = [c for c, _ in sort_num if c != 'target'] + [c for c, _ in sort_cat]
        train = train[self.use_col_]
        self.cat_col_ = train.select_dtypes(exclude=['number']).columns.values
        self.num_col_ = train.select_dtypes(include=['number']).columns.values
        self.means_ = {col: train[col].mean(skipna=True) for col in self.num_col_}
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = _as_object(X)[self.use_col_].copy()
        for col in self.num_col_:
            df[col] = df[col].fillna(self.means_[col])
        for col in self.cat_col_:
            df[col] = df[col].fillna('NA')
        cat_col = self.cat_col_
        cc = list(combinations(cat_col, 2))
        comb2 = pd.concat([df[c[1]] + df[c[0]] for c in cc], axis=1, keys=[c[1] + c[0] for c in cc])
        cat_col_ex_v22 = np.delete(cat_col, np.where(cat_col == 'v22'))
        cc_v22_1 = list(product(['v22'], list(combinations(cat_col_ex_v22, 2))))
        comb_v22 = pd.concat([df[c[0]] + df[c[1][0]] + df[c[1][1]] for c in cc_v22_1], axis=1,
                             keys=[c[0] + c[1][0] + c[1][1] for c in cc_v22_1])
        df = pd.concat([df, comb2, comb_v22], axis=1)
        rest = np.delete(cat_col, np.isin(cat_col, DEL_LIST))
        cc_v22_11 = list(product(['v22'], list(combinations(rest, 10))))
        comb11 = pd.concat([df[col[0]] + df[col[1][0]] + df[col[1][1]] + df[col[1][2]] + df[col[1][3]]
                            + df[col[1][4]] + df[col[1][5]] + df[col[1][6]] + df[col[1][7]] + df[col[1][8]]
                            + df[col[1][9]] for col in cc_v22_11], axis=1,
                           keys=[col[0] + ''.join(col[1]) for col in cc_v22_11])
        return _as_object(pd.concat([df, comb11], axis=1))


class AuthorCatBoost(ClassifierMixin, BaseEstimator):
    """Cells 39, 42, 44: CatBoost with every text column as a categorical feature."""

    def __init__(self, random_state: int = 432013, depth: int = 6, l2_leaf_reg: float = 3) -> None:
        self.random_state = random_state
        self.depth = depth
        self.l2_leaf_reg = l2_leaf_reg

    def _params(self) -> dict[str, Any]:
        return {"loss_function": "Logloss", "eval_metric": "Logloss", "learning_rate": 0.03,
                "iterations": 2400, "l2_leaf_reg": self.l2_leaf_reg, "random_seed": self.random_state,
                "subsample": 0.66, "od_type": "Iter", "rsm": 0.2, "depth": self.depth,
                "border_count": 128, "thread_count": N_JOBS}

    def fit(self, X: pd.DataFrame, y: Any) -> "AuthorCatBoost":
        self.classes_ = np.unique(y)
        self.cat_col_ = X.select_dtypes(exclude=['number']).columns.values
        self.model_ = cat.CatBoostClassifier(**self._params())
        self.model_.fit(cat.Pool(X, label=np.asarray(y), cat_features=self.cat_col_), verbose=0)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return np.asarray(self.model_.predict_proba(cat.Pool(X, cat_features=self.cat_col_)))

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.classes_[self.predict_proba(X).argmax(axis=1)]


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    return Pipeline([("features", AuthorFeatures()), ("model", AuthorCatBoost())])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    train, held = frame.loc[~test], frame.loc[test]
    pipeline.fit(train.drop(columns=[TARGET]), train[TARGET].to_numpy())
    probabilities = pipeline.predict_proba(held.drop(columns=[TARGET]))[:, 1]
    metric = roc_auc_score(held[TARGET], probabilities)
    labels = kaggle.labels_at_share(probabilities, float(train[TARGET].mean()))
    return RunResult(float(metric), frame.index[test].to_numpy(), labels)
