"""CES adapter: Kaggle kernel osciiart/homecreditrisk-extensive-eda-baseline-model-jp (E70, 03.11.2026).

home-credit-default-risk: whether a client will have payment difficulties. The
notebook's model re-expressed as a scikit-learn Pipeline; the notebook is not executed.
Cell numbers are those of the .ipynb. The notebook is a Japanese-annotated version of
shivamb's kernel with two side tables instead of five; the model code is the same.

  frame    — application_train joined with per-client means of two side tables
             (cells 72, 74): previous_application ("p_", SK_ID_PREV replaced by the
             client's count of previous applications) and bureau ("b_", with
             buro_count); each side table first gets one-hot columns for its text
             columns (cell 72). These are the author's data, not fitted to anything, so
             they are columns of the frame; MSS disturbs the competition's own columns
             (20.10/4).
  encode   — text columns of the application as pd.factorize codes (cells 70, 72),
             here fitted on the training part, unseen values -1; SK_ID_CURR dropped
             (cell 74, ignore_features).
  model    — LightGBM gbdt, binary, lr 0.01, 48 leaves, depth 7, colsample_bytree 0.8,
             subsample 0.9, reg_alpha 0.1, reg_lambda 0.1, min_split_gain 0.01,
             min_child_weight 1, up to 5000 iterations, stopping after 150 on AUC of a
             20 % split (random_state 18) of the rows it is trained on (cells 76, 78);
             predictions at the best iteration (cell 82).

The author factorizes train and test together; here only the training part is seen.
pandas no longer drops text columns from a group mean, so the means take numeric
columns only, which is what the author's pandas did. subsample without bagging_freq
draws no bags, as in the author's LightGBM. Side tables are read only for the clients in
the frame; a one-hot column of a category that none of them has would be all zeros.
Not carried over: EDA and plots (cells 2–68, among them reading bureau_balance,
credit_card_balance, POS_CASH_balance and installments_payments, which no feature
uses), feature importance (cell 80), submission (cell 82).

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
ROC AUC, predictions are labels at the training part's class share (20.10/5).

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

NAME = "osciiart/homecreditrisk-extensive-eda-baseline-model-jp"
COMPETITION = "home-credit-default-risk"
TASK = "binary"
TARGET = "TARGET"
METRIC = "roc_auc"
MSS_COLUMNS = ("DAYS_BIRTH", "DAYS_ID_PUBLISH", "DAYS_EMPLOYED")  # 20.10/4
# The LightGBM settings live inside the wrapper; mpfi moves them by name (PPS).
MODEL_PARAMS = ("max_depth", "min_child_samples")
SPLIT_SEED = kaggle.SPLIT_SEED
KEY = "SK_ID_CURR"

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))
# side table, prefix of its mean columns, whether SK_ID_PREV becomes a row count
SIDE = (
    ("previous_application", "p_", True),
    ("bureau", "b_", False),
)


def _read_for(path: Path, clients: set[int]) -> pd.DataFrame:
    parts = [
        chunk[chunk[KEY].isin(clients)]
        for chunk in pd.read_csv(path, chunksize=1_000_000, low_memory=False)
    ]
    return pd.concat(parts, ignore_index=True)


def _side_means(folder: Path, clients: set[int]) -> pd.DataFrame:
    out = pd.DataFrame(index=pd.Index(sorted(clients), name=KEY))
    for stem, prefix, count_prev in SIDE:
        table = _read_for(folder / f"{stem}.csv", clients)
        text = [c for c in table.columns if table[c].dtype == object or pd.api.types.is_string_dtype(table[c])]
        for column in text:
            table = pd.concat([table, pd.get_dummies(table[column], prefix=column)], axis=1)
        if count_prev:
            counts = table.groupby(KEY)["SK_ID_PREV"].count()
            table["SK_ID_PREV"] = table[KEY].map(counts)
        means = table.groupby(KEY).mean(numeric_only=True)
        if stem == "bureau":
            means["buro_count"] = table.groupby(KEY)["SK_ID_BUREAU"].count()
        out = out.join(means.add_prefix(prefix))
    return out


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    folder = Path(kaggle.frame_cli.DATA_DIR) / COMPETITION / "data"
    side = _side_means(folder, set(frame[KEY]))
    frame = frame.merge(side, left_on=KEY, right_index=True, how="left")
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


class Factorize(BaseEstimator, TransformerMixin):
    def fit(self, X: pd.DataFrame, y: Any = None) -> "Factorize":
        self.codes_ = {
            c: pd.Index(pd.factorize(X[c])[1])
            for c in X.columns
            if not pd.api.types.is_numeric_dtype(X[c])
        }
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = X.drop(columns=[KEY], errors="ignore").copy()
        for column, uniques in self.codes_.items():
            out[column] = uniques.get_indexer(out[column])
        return out


class EarlyStoppedLightGBM(ClassifierMixin, BaseEstimator):
    """The author's lgb.train call: stopping on a 20 % split of the rows it is given."""

    def __init__(self, params: dict[str, Any] | None = None, stopping_rounds: int = 150,
                 valid_seed: int = 18, random_state: int = 0, max_depth: int = 7,
                 min_child_samples: int = 20) -> None:
        self.params = params
        self.stopping_rounds = stopping_rounds
        self.valid_seed = valid_seed
        self.random_state = random_state
        self.max_depth = max_depth
        self.min_child_samples = min_child_samples

    def fit(self, X: pd.DataFrame, y: Any) -> "EarlyStoppedLightGBM":
        self.classes_ = np.unique(y)
        # LightGBM 4 refuses JSON characters in feature names, which the one-hot side
        # columns carry ("Audio/Video"); a bare matrix keeps the same columns in order.
        X_fit, X_valid, y_fit, y_valid = train_test_split(
            np.asarray(X, dtype=float), y, test_size=0.2, random_state=self.valid_seed
        )
        params = {**(self.params or {}), "seed": self.random_state, "num_threads": N_JOBS,
                  "deterministic": True, "verbose": -1, "max_depth": self.max_depth,
                  "min_child_samples": self.min_child_samples}
        fit_set = lgb.Dataset(X_fit, label=y_fit)
        self.booster_ = lgb.train(
            params,
            fit_set,
            valid_sets=[lgb.Dataset(X_valid, label=y_valid, reference=fit_set)],
            callbacks=[lgb.early_stopping(self.stopping_rounds, verbose=False)],
        )
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        positive = self.booster_.predict(
            np.asarray(X, dtype=float), num_iteration=self.booster_.best_iteration
        )
        return np.column_stack([1 - positive, positive])

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.classes_[(self.predict_proba(X)[:, 1] >= 0.5).astype(int)]


PARAMS = {
    "task": "train", "boosting_type": "gbdt", "objective": "binary", "metric": "auc",
    "learning_rate": 0.01, "num_leaves": 48, "num_iteration": 5000,
    "colsample_bytree": 0.8, "subsample": 0.9, "max_depth": 7, "reg_alpha": 0.1,
    "reg_lambda": 0.1, "min_split_gain": 0.01, "min_child_weight": 1,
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
