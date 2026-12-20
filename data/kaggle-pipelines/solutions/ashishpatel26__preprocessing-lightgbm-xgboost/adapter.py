"""CES adapter: Kaggle kernel ashishpatel26/preprocessing-lightgbm-xgboost (E70, 31.10.2026).

santander-value-prediction-challenge: the value of a customer's transactions. The
notebook's pipeline re-expressed as a scikit-learn Pipeline; the notebook is not
executed. Cell numbers are those of preprocessing-lightgbm-xgboost.ipynb.

  select   — ID dropped (cell 6); columns from the third on whose count of zeros reaches
             4459 · 0.98 dropped (cell 13: the author's row count of the whole train.csv,
             so on the training part of 3567 rows no column reaches it and nothing is
             dropped — kept as written); every column equal to an earlier one dropped
             (cell 16); columns with fewer than two distinct values dropped (cells 18–19).
             Cell 14 finds constant columns but drops them from train_df/test_df, which
             are not used again, so it changes nothing and is not carried over.
  decomp   — PCA, TruncatedSVD, FastICA, GaussianRandomProjection (eps 0.1) and
             SparseRandomProjection (dense), 97 components each, random_state 17, fitted on
             the selected columns and appended in the author's order pca_i, ica_i, tsvd_i,
             grp_i, srp_i for i = 1…97 (cell 33).
  model    — log1p of the target (cell 6); a 20 % split of the rows it is trained on
             (random_state 42, cell 42) for early stopping; LightGBM dart, lr 0.01, 200
             leaves, feature_fraction 0.5, bagging_fraction 0.5 every 4 iterations,
             reg_alpha 0.3, reg_lambda 0.1, min_child_weight 10, zero_as_missing, up to
             5000 rounds, stopping after 100 (cell 38); XGBoost reg:linear, eta 0.005,
             max_depth 10, subsample 0.7, colsample_bytree 0.5, alpha 0, random_state 5, up
             to 2000 rounds, stopping after 30 on the split (cell 40); both back through
             expm1 and averaged (cell 44, the last submission sub_lgb_xgb.csv, 21.10/1).

Seeds: the run's model seed s moves every seed of the author by s: the decompositions
17 + s, XGBoost 5 + s, LightGBM its default seeds (data 1, feature_fraction 2, bagging 3,
drop 4, objective 5, extra 6) + s, so s = 0 is the author's run. The early-stopping split
keeps the author's 42.

Behaviour on today's libraries (20.10/7), the same as the E71 check gives the original:
LightGBM 4 turns early stopping off in dart mode, so all 5000 rounds are boosted;
reg:linear is the old name of reg:squarederror; the trees up to the best iteration
(the author's ntree_limit) are taken by iteration_range. In cell 13 a column without a
single zero would raise IndexError in the author's comprehension; here it counts zero
zeros (none such in the training part).

Not carried over: head/info/NaN printouts (cells 3–4, 7–8, 12), the unused
SumZeros/SumValues/OtherAgg/KMeans/PCA helpers (cells 22–31, their calls commented out
or absent), explained-variance printouts (cells 34–35), feature importance (cell 42),
the single-model submission files (cell 44), and the unused imports (catboost, seaborn,
TSNE).

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
RMSLE (the competition's), predictions are target values.

Data: the competition's training frame as check-data built it (E65), cached as
<data_dir>/frame.parquet on first load.
"""

import os
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin
from sklearn.decomposition import PCA, FastICA, TruncatedSVD
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.random_projection import GaussianRandomProjection, SparseRandomProjection

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "ashishpatel26/preprocessing-lightgbm-xgboost"
COMPETITION = "santander-value-prediction-challenge"
TASK = "regression"
TARGET = "target"
METRIC = "rmsle"
MSS_COLUMNS = ("f190486d6", "024c577b9", "5c6487af1")  # 20.10/4
# The boosters are built in fit; mpfi moves their settings by these names (PPS).
MODEL_PARAMS = ("num_leaves", "max_depth")
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))
AUTHOR_ROWS = 4459
ZERO_SHARE = 0.98
N_COMP = 97
LGB_SEEDS = {"data_random_seed": 1, "feature_fraction_seed": 2, "bagging_seed": 3,
             "drop_seed": 4, "objective_seed": 5, "extra_seed": 6}
LGB_PARAMS = {
    "task": "train", "boosting_type": "dart", "objective": "regression", "metric": "rmse",
    "learning_rate": 0.01, "feature_fraction": 0.50, "bagging_fraction": 0.50,
    "bagging_freq": 4, "reg_alpha": 0.3, "reg_lambda": 0.1, "min_child_weight": 10,
    "zero_as_missing": True,
}
XGB_PARAMS = {"objective": "reg:linear", "eval_metric": "rmse", "eta": 0.005,
              "subsample": 0.7, "colsample_bytree": 0.5, "alpha": 0}


def _zero_count(column: pd.Series) -> int:
    return int((column == 0).sum())


def _duplicates(X: pd.DataFrame) -> list[str]:
    """Columns equal (np.array_equal) to an earlier column, as cell 16 finds them."""
    values = X.to_numpy(dtype=np.float64)
    kept: dict[bytes, list[int]] = {}
    dropped = []
    for j, name in enumerate(X.columns):
        v = values[:, j]
        key = v.tobytes()
        earlier = kept.setdefault(key, [])
        if any(np.array_equal(values[:, i], v) for i in earlier):
            dropped.append(name)
        else:
            earlier.append(j)
    return dropped


class AuthorSelection(BaseEstimator, TransformerMixin):
    """Cells 6, 13, 16, 18–19: columns kept by the training rows."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorSelection":
        X = X.drop(columns=["ID"], errors="ignore")
        sparse = [c for c in X.columns[2:] if _zero_count(X[c]) >= AUTHOR_ROWS * ZERO_SHARE]
        X = X.drop(columns=sparse)
        X = X.drop(columns=_duplicates(X))
        constant = [c for c in X.columns if len(np.unique(X[c])) < 2]
        self.columns_ = [c for c in X.columns if c not in set(constant)]
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return X[self.columns_]


class AuthorDecompositions(BaseEstimator, TransformerMixin):
    """Cell 33: five decompositions of the selected columns appended to them."""

    def __init__(self, n_components: int = N_COMP, random_state: int = 0) -> None:
        self.n_components = n_components
        self.random_state = random_state

    def _new(self) -> dict[str, Any]:
        seed = 17 + self.random_state
        n = self.n_components
        return {
            "pca": PCA(n_components=n, random_state=seed),
            "tsvd": TruncatedSVD(n_components=n, random_state=seed),
            "ica": FastICA(n_components=n, random_state=seed),
            "grp": GaussianRandomProjection(n_components=n, eps=0.1, random_state=seed),
            "srp": SparseRandomProjection(n_components=n, dense_output=True, random_state=seed),
        }

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorDecompositions":
        self.decompositions_ = self._new()
        for decomposition in self.decompositions_.values():
            decomposition.fit(X)
        return self

    # The author takes the training rows' components from fit_transform, which for PCA,
    # TruncatedSVD and FastICA is not bit-equal to fit followed by transform.
    def fit_transform(self, X: pd.DataFrame, y: Any = None, **fit_params: Any) -> pd.DataFrame:
        self.decompositions_ = self._new()
        projected = {k: d.fit_transform(X) for k, d in self.decompositions_.items()}
        return self._append(X, projected)

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return self._append(X, {k: d.transform(X) for k, d in self.decompositions_.items()})

    def _append(self, X: pd.DataFrame, projected: dict[str, np.ndarray]) -> pd.DataFrame:
        columns = {
            f"{k}_{i}": projected[k][:, i - 1]
            for i in range(1, self.n_components + 1)
            for k in ("pca", "ica", "tsvd", "grp", "srp")
        }
        return pd.concat([X, pd.DataFrame(columns, index=X.index)], axis=1)


class LgbXgbBlend(RegressorMixin, BaseEstimator):
    """Cells 38, 40, 42, 44: LightGBM and XGBoost on log1p, averaged after expm1."""

    def __init__(self, num_leaves: int = 200, max_depth: int = 10, valid_seed: int = 42,
                 random_state: int = 0) -> None:
        self.num_leaves = num_leaves
        self.max_depth = max_depth
        self.valid_seed = valid_seed
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y: Any) -> "LgbXgbBlend":
        target = np.log1p(np.asarray(y, dtype=float))
        dev_X, val_X, dev_y, val_y = train_test_split(
            X, target, test_size=0.2, random_state=self.valid_seed
        )
        lgb_params = {**LGB_PARAMS, "num_leaves": self.num_leaves, "max_depth": -1,
                      **{k: v + self.random_state for k, v in LGB_SEEDS.items()},
                      "num_threads": N_JOBS, "verbose": -1}
        self.lgb_ = lgb.train(
            lgb_params, lgb.Dataset(dev_X, label=dev_y), 5000,
            valid_sets=[lgb.Dataset(val_X, label=val_y)],
            callbacks=[lgb.early_stopping(100, verbose=False)],
        )
        xgb_params = {**XGB_PARAMS, "max_depth": self.max_depth,
                      "random_state": 5 + self.random_state, "nthread": N_JOBS, "verbosity": 0}
        tr_data, va_data = xgb.DMatrix(dev_X, dev_y), xgb.DMatrix(val_X, val_y)
        self.xgb_ = xgb.train(
            xgb_params, tr_data, 2000, evals=[(tr_data, "train"), (va_data, "valid")],
            maximize=False, early_stopping_rounds=30, verbose_eval=False,
        )
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        pred_lgb = np.expm1(self.lgb_.predict(X, num_iteration=self.lgb_.best_iteration))
        pred_xgb = np.expm1(self.xgb_.predict(
            xgb.DMatrix(X), iteration_range=(0, self.xgb_.best_iteration + 1)
        ))
        return (pred_lgb + pred_xgb) / 2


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
        ("select", AuthorSelection()),
        ("decomp", AuthorDecompositions()),
        ("model", LgbXgbBlend()),
    ])


def rmsle(y: Any, y0: Any) -> float:
    return float(np.sqrt(np.mean(np.power(np.log1p(y) - np.log1p(y0), 2))))


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    features = frame.drop(columns=[TARGET])
    pipeline.fit(features.loc[~test], frame.loc[~test, TARGET])
    predicted = pipeline.predict(features.loc[test])
    return RunResult(rmsle(frame.loc[test, TARGET], predicted), frame.index[test].to_numpy(), predicted)
