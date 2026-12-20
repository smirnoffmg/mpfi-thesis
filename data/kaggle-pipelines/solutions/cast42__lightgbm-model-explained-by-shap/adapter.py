"""CES adapter: Kaggle kernel cast42/lightgbm-model-explained-by-shap (E70, 05.11.2026).

home-credit-default-risk: whether a client will have payment difficulties. The
notebook's model re-expressed as a scikit-learn Pipeline; the notebook is not executed.
Cell numbers are those of lightgbm-model-explained-by-shap.ipynb.

  frame    — application_train joined, in the author's order, with per-client means of
             five side tables (cell 4, feature code of the kernel
             ogrellier/good-fun-with-ligthgbm, cell 3): bureau with one-hot CREDIT_ACTIVE,
             CREDIT_CURRENCY, CREDIT_TYPE (prefixes "ca_", "cu_", "ty_"), the bureau's
             bureau_balance means ("avg_buro_", with one-hot STATUS and buro_count) and
             SK_ID_BUREAU replaced by the client's count of bureau rows;
             previous_application with one-hot text columns (uint8) and SK_ID_PREV
             replaced by the client's count; POS_CASH_balance with one-hot
             NAME_CONTRACT_STATUS (no prefix); credit_card_balance ("cc_bal_", one-hot
             status "cc_bal_status__"); installments_payments ("inst_"). Merged with
             pandas' default suffixes, so the names are the author's (AMT_ANNUITY_x,
             SK_ID_PREV_y, ...). These are the author's data, not fitted to anything, so
             they are columns of the frame; MSS disturbs the competition's own columns
             (20.10/4).
  encode   — text columns of the application as pd.factorize codes fitted on the training
             table, the test table mapped through the same index, unseen values -1 (cell 4).
             SK_ID_CURR stays a feature, as in the author's `data`.
  model    — lgb.train with the author's params (cell 7): no objective, so LightGBM's
             default L2 regression on the 0/1 target, metric AUC, gbdt, colsample_bytree
             0.9234, num_leaves 13, max_depth -1, n_estimators 200 (overrides the 2500
             rounds of the call), min_child_samples 399, min_child_weight 0.1, reg_alpha 2,
             reg_lambda 5, subsample 0.855 (no bagging_freq: no bags drawn); stopping after
             30 rounds on the AUC of a stratified 20 % split (random_state 1301, fixed by
             the author) of the rows it is trained on (cells 5, 6, 8); predictions clipped
             to [0, 1] (cell 57).

The author's params carry no seed; LightGBM's default seeds are replaced by the run seed.
The author's num_threads 4 becomes CES_N_JOBS. pandas no longer drops text columns from a
group mean, so the means take numeric columns only, which is what the author's pandas did;
text columns of the side tables are found by object or string dtype (pandas 3 reads
strings as `str`). LightGBM 4 refuses JSON characters in feature names ("Cash X-Sell:
low"), so the model gets a bare matrix with the same columns in order. Side tables are
read only for the clients in the frame (and the bureau rows of those clients); a one-hot
column of a category that none of them has would be all zeros.
Not carried over: the AUC on the full training table (cell 9, a print), shap values and
plots (cells 11–18, 25–54), data displays (cells 20–23, 27–28, 33–39, 46–47, 50, 58),
the submission file (cell 59).

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
ROC AUC of the clipped scores, predictions are labels at the training part's class
share (20.10/5).

Data: the competition's training frame as check-data built it (E65) with the side-table
means, cached as <data_dir>/frame.parquet on first load.
"""

import os
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "cast42/lightgbm-model-explained-by-shap"
COMPETITION = "home-credit-default-risk"
TASK = "binary"
TARGET = "TARGET"
METRIC = "roc_auc"
MSS_COLUMNS = ("DAYS_BIRTH", "DAYS_ID_PUBLISH", "DAYS_EMPLOYED")  # 20.10/4
# The LightGBM settings live inside the wrapper; mpfi moves them by name (PPS).
MODEL_PARAMS = ("num_leaves", "min_child_samples")
SPLIT_SEED = kaggle.SPLIT_SEED
KEY = "SK_ID_CURR"

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))


def _is_text(column: pd.Series) -> bool:
    return pd.api.types.is_object_dtype(column) or pd.api.types.is_string_dtype(column)


def _read_for(path: Path, key: str, ids: set[int]) -> pd.DataFrame:
    parts = [
        chunk[chunk[key].isin(ids)]
        for chunk in pd.read_csv(path, chunksize=1_000_000, low_memory=False)
    ]
    return pd.concat(parts, ignore_index=True)


def _count_into(table: pd.DataFrame, column: str) -> pd.DataFrame:
    counts = table[[KEY, column]].groupby(KEY).count()
    table[column] = table[KEY].map(counts[column])
    return table


def side_means(folder: Path, clients: set[int]) -> list[pd.DataFrame]:
    """The author's five per-client mean tables (cell 4), in the order they are merged."""
    buro = _read_for(folder / "bureau.csv", KEY, clients)
    buro_bal = _read_for(folder / "bureau_balance.csv", "SK_ID_BUREAU", set(buro["SK_ID_BUREAU"]))
    buro_bal = pd.concat(
        [buro_bal, pd.get_dummies(buro_bal.STATUS, prefix="buro_bal_status")], axis=1
    ).drop("STATUS", axis=1)
    buro_counts = buro_bal[["SK_ID_BUREAU", "MONTHS_BALANCE"]].groupby("SK_ID_BUREAU").count()
    buro_bal["buro_count"] = buro_bal["SK_ID_BUREAU"].map(buro_counts["MONTHS_BALANCE"])
    avg_buro_bal = buro_bal.groupby("SK_ID_BUREAU").mean()
    avg_buro_bal.columns = ["avg_buro_" + f for f in avg_buro_bal.columns]

    buro_full = pd.concat(
        [
            buro,
            pd.get_dummies(buro.CREDIT_ACTIVE, prefix="ca_"),
            pd.get_dummies(buro.CREDIT_CURRENCY, prefix="cu_"),
            pd.get_dummies(buro.CREDIT_TYPE, prefix="ty_"),
        ],
        axis=1,
    )
    buro_full = buro_full.merge(
        right=avg_buro_bal.reset_index(), how="left", on="SK_ID_BUREAU", suffixes=("", "_bur_bal")
    )
    avg_buro = _count_into(buro_full, "SK_ID_BUREAU").groupby(KEY).mean(numeric_only=True)

    prev = _read_for(folder / "previous_application.csv", KEY, clients)
    prev_dum = pd.DataFrame()
    for f in [c for c in prev.columns if _is_text(prev[c])]:
        prev_dum = pd.concat([prev_dum, pd.get_dummies(prev[f], prefix=f).astype(np.uint8)], axis=1)
    prev = pd.concat([prev, prev_dum], axis=1)
    avg_prev = _count_into(prev, "SK_ID_PREV").groupby(KEY).mean(numeric_only=True)

    pos = _read_for(folder / "POS_CASH_balance.csv", KEY, clients)
    pos = pd.concat([pos, pd.get_dummies(pos["NAME_CONTRACT_STATUS"])], axis=1)
    avg_pos = _count_into(pos, "SK_ID_PREV").groupby(KEY).mean(numeric_only=True)

    cc_bal = _read_for(folder / "credit_card_balance.csv", KEY, clients)
    cc_bal = pd.concat(
        [cc_bal, pd.get_dummies(cc_bal["NAME_CONTRACT_STATUS"], prefix="cc_bal_status_")], axis=1
    )
    avg_cc_bal = _count_into(cc_bal, "SK_ID_PREV").groupby(KEY).mean(numeric_only=True)
    avg_cc_bal.columns = ["cc_bal_" + f for f in avg_cc_bal.columns]

    inst = _read_for(folder / "installments_payments.csv", KEY, clients)
    avg_inst = _count_into(inst, "SK_ID_PREV").groupby(KEY).mean()
    avg_inst.columns = ["inst_" + f for f in avg_inst.columns]
    return [avg_buro, avg_prev, avg_pos, avg_cc_bal, avg_inst]


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    folder = Path(kaggle.frame_cli.DATA_DIR) / COMPETITION / "data"
    for means in side_means(folder, set(frame[KEY])):
        frame = frame.merge(right=means.reset_index(), how="left", on=KEY)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


class Factorize(BaseEstimator, TransformerMixin):
    def fit(self, X: pd.DataFrame, y: Any = None) -> "Factorize":
        self.codes_ = {c: pd.Index(pd.factorize(X[c])[1]) for c in X.columns if _is_text(X[c])}
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = X.copy()
        for column, uniques in self.codes_.items():
            out[column] = uniques.get_indexer(out[column])
        return out


class EarlyStoppedLightGBM(ClassifierMixin, BaseEstimator):
    """The author's lgb.train call: stopping on a stratified 20 % split of the rows given."""

    def __init__(self, params: dict[str, Any] | None = None, stopping_rounds: int = 30,
                 valid_seed: int = 1301, random_state: int = 0, num_leaves: int = 13,
                 min_child_samples: int = 399) -> None:
        self.params = params
        self.stopping_rounds = stopping_rounds
        self.valid_seed = valid_seed
        self.random_state = random_state
        self.num_leaves = num_leaves
        self.min_child_samples = min_child_samples

    def fit(self, X: pd.DataFrame, y: Any) -> "EarlyStoppedLightGBM":
        self.classes_ = np.unique(y)
        X_fit, X_valid, y_fit, y_valid = train_test_split(
            np.asarray(X, dtype=float), y, test_size=0.2, shuffle=True, stratify=y,
            random_state=self.valid_seed,
        )
        params = {**(self.params or {}), "seed": self.random_state, "num_threads": N_JOBS,
                  "deterministic": True, "num_leaves": self.num_leaves,
                  "min_child_samples": self.min_child_samples}
        fit_set = lgb.Dataset(X_fit, label=y_fit)
        self.booster_ = lgb.train(
            params,
            fit_set,
            2500,
            valid_sets=[lgb.Dataset(X_valid, label=y_valid, reference=fit_set)],
            callbacks=[lgb.early_stopping(self.stopping_rounds, verbose=False)],
        )
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        positive = np.clip(self.booster_.predict(np.asarray(X, dtype=float)), 0, 1)
        return np.column_stack([1 - positive, positive])

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.classes_[(self.predict_proba(X)[:, 1] >= 0.5).astype(int)]


PARAMS = {
    "metric": "auc", "boosting_type": "gbdt", "colsample_bytree": 0.9234, "num_leaves": 13,
    "max_depth": -1, "n_estimators": 200, "min_child_samples": 399, "min_child_weight": 0.1,
    "reg_alpha": 2, "reg_lambda": 5, "subsample": 0.855, "verbose": -1,
}


def build_pipeline() -> Pipeline:
    return Pipeline([("encode", Factorize()), ("model", EarlyStoppedLightGBM(dict(PARAMS)))])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    features = frame.drop(columns=[TARGET])
    pipeline.fit(features.loc[~test], frame.loc[~test, TARGET])
    probabilities = pipeline.predict_proba(features.loc[test])[:, 1]
    metric = roc_auc_score(frame.loc[test, TARGET], probabilities)
    labels = kaggle.labels_at_share(probabilities, float(frame.loc[~test, TARGET].mean()))
    return RunResult(float(metric), frame.index[test].to_numpy(), labels)
