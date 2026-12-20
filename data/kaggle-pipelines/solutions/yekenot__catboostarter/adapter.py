"""CES adapter: Kaggle kernel yekenot/catboostarter (E70, 31.10.2026).

home-credit-default-risk: whether a client will have payment difficulties. The
script's model re-expressed as a scikit-learn Pipeline; the script is not executed.
Line numbers are those of catboostarter.py.

  frame    — application_train joined with per-client means of four side tables
             (lines 18–80): POS_CASH_balance ("pos_"), credit_card_balance ("cc_"),
             bureau ("bureau_") and previous_application ("prev_"). In each table every
             text column is replaced by the client's number of distinct values of it
             (NUNIQUE_..., NaN counted as the value "nan", lines 19–58), SK_ID_PREV and
             SK_ID_BUREAU are dropped, the rest averaged per client, in the author's
             column order. These are the author's data, not fitted to anything, so they
             are columns of the frame; MSS disturbs the competition's own columns (20.10/4).
  encode   — SK_ID_CURR dropped (lines 82–83); the application's text columns label-encoded
             as strings (LabelEncoder, lines 94–96), each part on its own values as the
             author encodes train and test apart (kept: a category missing from one part
             shifts the codes of the other); gaps filled with -1 (lines 98–99).
  model    — CatBoostClassifier (lines 109–121): 1000 iterations, lr 0.1, depth 7,
             l2_leaf_reg 40, Bernoulli subsample 0.7, scale_pos_weight 5, the text
             columns as categorical features (lines 85–91), stopping after 45 iterations
             without gain in AUC on 10 % of the rows it is trained on (train_test_split,
             random_state 17, lines 102–103), the best iteration kept (lines 123–127).

The author merges the side means into the application with pandas suffixes where names
collide (AMT_ANNUITY_x/_y, MONTHS_BALANCE_x/_y ...); here every side column carries the
prefix of its table instead. The model sees the same columns in the same order. Side
tables are read only for the clients in the frame; a client's means and counts do not
depend on other clients. The author's seed is random_seed 17; here the run's model seed is
given as random_seed, the validation split stays at 17. Threads: CES_N_JOBS (the
author's default is all cores; CatBoost builds the same trees). Training log is off.

Not carried over: application_test and the submission (lines 10, 15, 135–137), the
feature-importance plot (lines 129–132), the printed validation AUC (line 134).

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
ROC AUC, predictions are labels at the training part's class share (20.10/5).

Data: the competition's training frame as check-data built it (E65) with the side-table
features, cached as <data_dir>/frame.parquet on first load.
"""

import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "yekenot/catboostarter"
COMPETITION = "home-credit-default-risk"
TASK = "binary"
TARGET = "TARGET"
METRIC = "roc_auc"
MSS_COLUMNS = ("DAYS_BIRTH", "DAYS_ID_PUBLISH", "DAYS_EMPLOYED")  # 20.10/4
# The CatBoost settings live inside the wrapper; mpfi moves them by name (PPS).
MODEL_PARAMS = ("depth", "l2_leaf_reg")
SPLIT_SEED = kaggle.SPLIT_SEED
KEY = "SK_ID_CURR"

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))
# side table, prefix of its columns, suffix of its NUNIQUE columns, id columns dropped
SIDE = (
    ("POS_CASH_balance", "pos_", "_POS_CASH", ("SK_ID_PREV",)),
    ("credit_card_balance", "cc_", "_credit_card", ("SK_ID_PREV",)),
    ("bureau", "bureau_", "_bureau", ("SK_ID_BUREAU",)),
    ("previous_application", "prev_", "_previous_app", ("SK_ID_PREV",)),
)


def _is_text(column: pd.Series) -> bool:
    return column.dtype == object or pd.api.types.is_string_dtype(column)


def _as_str(column: pd.Series) -> np.ndarray:
    """astype(str) of the author's pandas: a gap becomes the string "nan"."""
    return column.astype(object).where(column.notna(), "nan").astype(str).to_numpy(dtype=str)


def _read_for(path: Path, clients: set[int]) -> pd.DataFrame:
    parts = [
        chunk[chunk[KEY].isin(clients)]
        for chunk in pd.read_csv(path, chunksize=1_000_000, low_memory=False)
    ]
    return pd.concat(parts, ignore_index=True)


def _side_features(table: pd.DataFrame, suffix: str, ids: tuple[str, ...]) -> pd.DataFrame:
    for column in [c for c in table.columns if _is_text(table[c])]:
        counts = pd.Series(_as_str(table[column]), index=table.index).groupby(table[KEY]).nunique()
        table = table.drop(columns=[column])
        table["NUNIQUE_" + column + suffix] = table[KEY].map(counts)
    return table.drop(columns=list(ids)).groupby(KEY).mean()


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    folder = Path(kaggle.frame_cli.DATA_DIR) / COMPETITION / "data"
    clients = set(frame[KEY])
    for stem, prefix, suffix, ids in SIDE:
        means = _side_features(_read_for(folder / f"{stem}.csv", clients), suffix, ids)
        frame = frame.merge(means.add_prefix(prefix), left_on=KEY, right_index=True, how="left")
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


class LabelEncodeEachPart(BaseEstimator, TransformerMixin):
    """Lines 83–99: text columns label-encoded on the rows given, gaps -1."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "LabelEncodeEachPart":
        self.text_ = [c for c in X.columns if _is_text(X[c])]
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = X.drop(columns=[KEY], errors="ignore").copy()
        for column in self.text_:
            if column in out.columns:
                out[column] = LabelEncoder().fit_transform(_as_str(out[column]))
        return out.fillna(-1)


class EarlyStoppedCatBoost(ClassifierMixin, BaseEstimator):
    """Lines 102–127: CatBoost stopping on a 10 % split of the rows it is given."""

    def __init__(self, cat_features: tuple[str, ...] = (), depth: int = 7,
                 l2_leaf_reg: float = 40, valid_seed: int = 17, random_state: int = 17) -> None:
        self.cat_features = cat_features
        self.depth = depth
        self.l2_leaf_reg = l2_leaf_reg
        self.valid_seed = valid_seed
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y: Any) -> "EarlyStoppedCatBoost":
        self.classes_ = np.unique(y)
        X_fit, X_valid, y_fit, y_valid = train_test_split(
            X, y, test_size=0.1, random_state=self.valid_seed
        )
        self.model_ = CatBoostClassifier(
            iterations=1000, learning_rate=0.1, depth=self.depth, l2_leaf_reg=self.l2_leaf_reg,
            bootstrap_type='Bernoulli', subsample=0.7, scale_pos_weight=5, eval_metric='AUC',
            metric_period=50, od_type='Iter', od_wait=45, random_seed=self.random_state,
            allow_writing_files=False, thread_count=N_JOBS, logging_level='Silent',
        )
        cats = [i for i, c in enumerate(X.columns) if c in set(self.cat_features)]
        self.model_.fit(X_fit, y_fit, eval_set=(X_valid, y_valid), cat_features=cats,
                        use_best_model=True)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return self.model_.predict_proba(X)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.classes_[(self.predict_proba(X)[:, 1] >= 0.5).astype(int)]


# The application's text columns: the author's cat_features (lines 85–91).
CAT_FEATURES = (
    "NAME_CONTRACT_TYPE", "CODE_GENDER", "FLAG_OWN_CAR", "FLAG_OWN_REALTY", "NAME_TYPE_SUITE",
    "NAME_INCOME_TYPE", "NAME_EDUCATION_TYPE", "NAME_FAMILY_STATUS", "NAME_HOUSING_TYPE",
    "OCCUPATION_TYPE", "WEEKDAY_APPR_PROCESS_START", "ORGANIZATION_TYPE", "FONDKAPREMONT_MODE",
    "HOUSETYPE_MODE", "WALLSMATERIAL_MODE", "EMERGENCYSTATE_MODE",
)


def build_pipeline() -> Pipeline:
    return Pipeline([
        ("encode", LabelEncodeEachPart()),
        ("model", EarlyStoppedCatBoost(cat_features=CAT_FEATURES)),
    ])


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
