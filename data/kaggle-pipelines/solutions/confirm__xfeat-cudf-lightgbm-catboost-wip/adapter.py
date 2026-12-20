"""CES adapter: Kaggle kernel confirm/xfeat-cudf-lightgbm-catboost-wip (E70, 03.11.2026).

bnp-paribas-cardif-claims-management: whether a claim can be accelerated. The notebook's
xfeat features and its blend of CatBoost and LightGBM re-expressed as a scikit-learn
Pipeline; the notebook is not executed and xfeat is not imported (its few transforms are
written out here with the same pandas calls). Cell numbers are those of
xfeat-cudf-lightgbm-catboost-wip.ipynb.

  features — the 25 columns of USECOLS over training and holdout rows together, as the
             author's train/test concatenation (cell 4; precedent skooch/xgboost):
             compress_df (float64 → float32, integers to the narrowest type over all
             rows); the 12 numeric columns (cell 6); the 13 text columns label encoded
             by first appearance, gaps -1 (cell 8); their 78 pairs concatenated with
             gaps as "_NaN_" and label encoded (cell 12); the 66 triples that contain
             v22 (cell 14, (4)); each numeric value as str(x)[:-2], gaps "NaN", label
             encoded (cell 14, (5)); the 66 pairwise sums of the numeric columns
             (cell 14, (6)); the 66 concatenations of v22 with ten of the other twelve
             text columns, label encoded (cell 14, (7)). 235 code columns, 78 numbers.
  encode   — xfeat.TargetEncoder of every code column for the LightGBM branch (cells 10,
             14 (2')–(7')): out of fold on the training rows (KFold 5, shuffled,
             random_state 111), on the holdout the mean of the five fold encoders; a
             code the fold has not seen gets 0. Fold means over the training part's
             target only (decision 02.11 c).
  model    — 0.6 · CatBoost + 0.4 · LightGBM (cell 16, last lines; the last submission,
             21.10/1). CatBoost: Logloss, lr 0.03, 3000 iterations, l2_leaf_reg 3,
             random_seed 432013, subsample 0.66, rsm 0.2, depth 6, border_count 128,
             od_type Iter (no eval set, so nothing stops early), on the 235 code columns
             as cat_features and the 78 numbers. LightGBM: binary, 32 leaves,
             feature_fraction 0.8, lr 0.03, max_bin 255, seed 1, min_data_in_leaf 20,
             3000 rounds, on the 235 target-encoded columns and the 78 numbers.

Seeds: the model seed s moves all three of the author's seeds together — CatBoost
432013 + s, LightGBM 1 + s, the encoding folds 111 + s — so seed 0 is the author's run.

Not transferred: the RAPIDS/cuDF setup and pip install (cells 0, 2; cuDF only moves the
same frames to a GPU), the feather files in ../working (cells 4–14 write them, cell 16
reads them back; here the frames pass in memory), head() and ls (cells 5, 7, 9, 11, 13,
15), the two single-model submissions (cell 16 writes them before the blend), the
LightGBM evaluation on its own training set every 30 rounds (valid_sets=[dtrain]; it
stops nothing) and the CatBoost log.

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
ROC AUC, predictions are labels at the training part's class share (20.10/5).
"""

import os
from itertools import combinations
from pathlib import Path
from typing import Any

import catboost as cat
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "confirm/xfeat-cudf-lightgbm-catboost-wip"
COMPETITION = "bnp-paribas-cardif-claims-management"
TASK = "binary"
TARGET = "target"
METRIC = "roc_auc"
MSS_COLUMNS = ("v22", "v50", "v56")  # 20.10/4
# The booster settings live inside the blend; mpfi moves them by name (PPS).
MODEL_PARAMS = ("num_leaves", "depth")
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))
USECOLS = [
    "v10", "v12", "v14", "v21", "v22", "v24", "v30", "v31", "v34", "v38",
    "v40", "v47", "v50", "v52", "v56", "v62", "v66", "v72", "v75", "v79",
    "v91", "v112", "v113", "v114", "v129",
]
_NUM_DTYPES = ["int16", "int32", "int64", "float32", "float64"]
TE_PREFIX = "te:"


def _compress(df: pd.DataFrame) -> pd.DataFrame:
    """xfeat.utils.compress_df."""
    for col in df.columns:
        col_type = df[col].dtype
        if col_type in _NUM_DTYPES:
            min_val, max_val = df[col].min(), df[col].max()
            if str(col_type).startswith("int"):
                for t in (np.int8, np.int16, np.int32, np.int64):
                    if min_val >= np.iinfo(t).min and max_val <= np.iinfo(t).max:
                        df[col] = df[col].astype(t)
                        break
            elif min_val >= np.finfo(np.float32).min and max_val <= np.finfo(np.float32).max:
                df[col] = df[col].astype(np.float32)
            else:
                df[col] = df[col].astype(np.float64)
    return df


def _codes(series: pd.Series) -> np.ndarray:
    """xfeat.LabelEncoder: codes by first appearance, gaps -1."""
    return series.factorize()[1].get_indexer(series)


def _concat(df: pd.DataFrame, fixed: list[str], rest: list[str], r: int) -> dict[str, pd.Series]:
    """xfeat.ConcatCombination(drop_origin=True, include_cols=fixed, r=r)."""
    out = {}
    for pairs in combinations(rest, r=r - len(fixed)):
        cols = fixed + list(pairs)
        ser = df[cols[0]].fillna("_NaN_").copy()
        for col in cols[1:]:
            ser = ser + df[col].fillna("_NaN_")
        out["".join(cols) + "_combi"] = ser
    return out


class XfeatFeatures(BaseEstimator, TransformerMixin):
    """Cells 4–14 over every row at once: training rows first, the holdout after."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "XfeatFeatures":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = _compress(X.reset_index(drop=True)[USECOLS].copy())
        num = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
        cats = [c for c in df.columns if c not in num]
        rest = [c for c in cats if c != "v22"]
        codes: dict[str, Any] = {c: _codes(df[c]) for c in cats}
        codes.update({k: _codes(v) for k, v in _concat(df, [], cats, 2).items()})
        codes.update({k: _codes(v) for k, v in _concat(df, ["v22"], rest, 3).items()})
        codes.update({
            c + "_rnum": _codes(df[c].fillna("NaN").apply(lambda x: str(x)[:-2])) for c in num
        })
        codes.update({k: _codes(v) for k, v in _concat(df, ["v22"], rest, 11).items()})
        sums = {a + b + "_combi": df[a] + df[b] for a, b in combinations(num, 2)}
        return pd.concat(
            [pd.DataFrame(codes), df[num], pd.DataFrame(sums)], axis=1
        ).set_index(X.index)


def _fold_means(x: np.ndarray, y: np.ndarray) -> pd.Series:
    return pd.Series(y).groupby(x).mean()


def _encode(means: pd.Series, x: np.ndarray) -> np.ndarray:
    return pd.Series(x).map(means).fillna(0.0).to_numpy(dtype=np.float32)


class OofTargetEncoder(BaseEstimator, TransformerMixin):
    """xfeat.TargetEncoder(fold=KFold(5, shuffle=True, random_state=111)) on the code columns."""

    def __init__(self, random_state: int = 0) -> None:
        self.random_state = random_state

    def _columns(self, X: pd.DataFrame) -> list[str]:
        return [c for c in X.columns if X[c].dtype == np.int64]

    def _folds(self, n: int) -> list[tuple[np.ndarray, np.ndarray]]:
        return list(KFold(n_splits=5, shuffle=True, random_state=111 + self.random_state).split(np.zeros(n)))

    def fit(self, X: pd.DataFrame, y: Any) -> "OofTargetEncoder":
        y = np.asarray(y, dtype=np.float32)
        self.means_ = {
            c: [_fold_means(X[c].to_numpy()[trn], y[trn]) for trn, _ in self._folds(len(X))]
            for c in self._columns(X)
        }
        return self

    def fit_transform(self, X: pd.DataFrame, y: Any = None, **_: Any) -> pd.DataFrame:
        self.fit(X, y)
        folds = self._folds(len(X))
        encoded = {}
        for c, means in self.means_.items():
            values = np.zeros(len(X))
            x = X[c].to_numpy()
            for (_, tst), m in zip(folds, means):
                values[tst] = _encode(m, x[tst])
            encoded[TE_PREFIX + c] = values
        return X.join(pd.DataFrame(encoded, index=X.index))

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        encoded = {
            TE_PREFIX + c: np.column_stack(
                [_encode(m, X[c].to_numpy()) for m in means]
            ).astype(np.float64).mean(axis=1)
            for c, means in self.means_.items()
        }
        return X.join(pd.DataFrame(encoded, index=X.index))


class CatLgbBlend(ClassifierMixin, BaseEstimator):
    """Cell 16: CatBoost on codes, LightGBM on target encodings, 0.6 / 0.4."""

    def __init__(self, random_state: int = 0, num_leaves: int = 32, depth: int = 6) -> None:
        self.random_state = random_state
        self.num_leaves = num_leaves
        self.depth = depth

    @staticmethod
    def _split(X: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
        te = [c for c in X.columns if c.startswith(TE_PREFIX)]
        cat_cols = [c[len(TE_PREFIX):] for c in te]
        num = [c for c in X.columns if not c.startswith(TE_PREFIX) and c not in cat_cols]
        return X[cat_cols + num], X[te + num], cat_cols

    def fit(self, X: pd.DataFrame, y: Any) -> "CatLgbBlend":
        self.classes_ = np.unique(y)
        y = pd.Series(np.asarray(y, dtype=np.float32))
        cat_X, lgb_X, cat_cols = self._split(X)
        params = {
            "objective": "binary", "metric": "binary_logloss", "verbosity": -1,
            "boosting_type": "gbdt", "num_leaves": self.num_leaves, "feature_fraction": 0.8,
            "bagging_fraction": 1.0, "bagging_freq": 0, "learning_rate": 0.03, "max_bin": 255,
            "seed": 1 + self.random_state, "min_data_in_leaf": 20, "num_threads": N_JOBS,
        }
        self.lgb_ = lgb.train(params, lgb.Dataset(lgb_X.values, y), num_boost_round=3000)
        self.cat_ = cat.CatBoostClassifier(
            loss_function="Logloss", eval_metric="Logloss", learning_rate=0.03, iterations=3000,
            l2_leaf_reg=3, random_seed=432013 + self.random_state, subsample=0.66, od_type="Iter",
            rsm=0.2, depth=self.depth, border_count=128, thread_count=N_JOBS,
            allow_writing_files=False, verbose=False,
        )
        self.cat_.fit(cat.Pool(cat_X, label=y, cat_features=cat_cols))
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        cat_X, lgb_X, _ = self._split(X)
        positive = 0.6 * self.cat_.predict_proba(cat_X)[:, 1] + 0.4 * self.lgb_.predict(lgb_X.values)
        return np.column_stack([1 - positive, positive])

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.classes_[(self.predict_proba(X)[:, 1] >= 0.5).astype(int)]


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
        ("features", XfeatFeatures()),
        ("encode", OofTargetEncoder()),
        ("model", CatLgbBlend()),
    ])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    train, held = frame.loc[~test], frame.loc[test]
    # The author's features are built over train and test together (cell 4); the rest
    # of the pipeline learns from the training rows only.
    prepare, rest = pipeline[:1], pipeline[1:]
    features = prepare.fit_transform(pd.concat([train, held]).drop(columns=[TARGET]))
    rest.fit(features.iloc[:len(train)], train[TARGET].to_numpy())
    probabilities = rest.predict_proba(features.iloc[len(train):])[:, 1]
    metric = roc_auc_score(held[TARGET], probabilities)
    labels = kaggle.labels_at_share(probabilities, float(train[TARGET].mean()))
    return RunResult(float(metric), held.index.to_numpy(), labels)
