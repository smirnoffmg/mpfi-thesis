"""CES adapter: Kaggle kernel fakhretdinovarthur/notebookf0621d36da (E70, 05.11.2026).

springleaf-marketing-response: whether a customer responds to a mailing. The notebook
(a course homework) writes three submissions: CatBoost (cell 24, submission.csv) and
two torch networks (cells 34 and 38). The author names none as chosen; by 21.10/1 the
last submission of a model on a protocol library is carried over, the CatBoost one.
Cell numbers are those of notebookf0621d36da.ipynb; the notebook is not executed.

  prepare — the author's TypeCaster (cells 8–9), fitted on the training part: a column
            is all-missing, constant, boolean, numeric (float32) or categorical — text,
            or numeric with at most 50 distinct values or at most 1 % distinct (and
            under 80 %), cast to strings; holdout categories are those of the training
            part, unseen values become gaps. Then the author's FillNans (cells 13–14):
            all-missing and constant columns dropped, numeric gaps take the training
            median, categorical gaps the token "__MISSING__", boolean gaps False, no
            missing indicators. ID leaves the features (cell 19) and categorical
            columns become strings (cell 20).
  model   — the mean test probability of five CatBoostClassifier (Logloss, eval AUC,
            1000 iterations, lr 0.004, depth 5, l2_leaf_reg 3, random_seed seed + fold),
            one per fold of a shuffled 5-fold StratifiedKFold (random_state 42, kept),
            each stopping on its validation fold (od_type Iter, od_wait 300,
            use_best_model), categorical columns as cat_features (cell 21). The fold
            probabilities are added as fifths in float32, as the author's test_pred is.

CatBoost runs on the CPU with CES_N_JOBS threads; the author ran it with
task_type="GPU" (cell 21; a Tesla T4 in kernel-metadata.json), where CatBoost's
defaults differ (border_count 128 instead of 254, Bayesian bootstrap instead of MVS).
Today's pandas reads text as the str dtype, which TypeCaster sends to its string branch,
as it did object text (no text column of this frame is bool-like, so the object-only
bool branch decides nothing).

Not carried over: shapes and head (cells 6, 10, 15, 22), the out-of-fold AUC of cell 21
(the fold models are still fitted with their validation folds), the pickle of the test
prediction (cell 23), the submission file (cell 24), the networks (cells 26–39, torch).

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
ROC AUC, predictions are labels at the training part's class share (20.10/5).

Data: the competition's training frame as check-data built it (E65), cached as
<data_dir>/frame.parquet on first load.
"""

import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "fakhretdinovarthur/notebookf0621d36da"
COMPETITION = "springleaf-marketing-response"
TASK = "binary"
TARGET = "target"
METRIC = "roc_auc"
MSS_COLUMNS = ("VAR_1082", "VAR_1180", "VAR_1081")  # 20.10/4
# The CatBoost settings live inside the fold wrapper; mpfi moves them by name (PPS).
MODEL_PARAMS = ("depth", "l2_leaf_reg")
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))
ID_COL = "ID"
MISSING = "__MISSING__"
BOOL_MAP = {"true": True, "false": False, "1": True, "0": False,
            "yes": True, "no": False, "y": True, "n": False}
KINDS = ["id", "all_missing", "constant", "bool", "numeric", "categorical", "text", "unknown"]


def _infer_types(df: pd.DataFrame, cat_max_unique: int = 50, cat_max_unique_ratio: float = 0.01,
                 min_non_null_for_text: int = 50) -> dict[str, str]:
    """TypeCaster.fit, cell 8: the kind of every column of the training part."""
    col_type: dict[str, str] = {}
    if ID_COL in df.columns:
        col_type[ID_COL] = "id"
    for col in df.columns:
        if col == ID_COL:
            continue
        s = df[col]
        non_null = s.dropna()
        if non_null.empty:
            col_type[col] = "all_missing"
            continue
        nunique = non_null.nunique(dropna=True)
        if nunique <= 1:
            col_type[col] = "constant"
            continue
        if pd.api.types.is_bool_dtype(s):
            col_type[col] = "bool"
            continue
        if pd.api.types.is_object_dtype(s):
            norm_vals = {str(v).strip().lower() for v in set(non_null.unique())}
            if norm_vals.issubset(BOOL_MAP) and nunique <= 2:
                col_type[col] = "bool"
                continue
        if pd.api.types.is_numeric_dtype(s):
            unique_ratio = nunique / max(1, non_null.shape[0])
            is_code = ((nunique <= cat_max_unique) or (unique_ratio <= cat_max_unique_ratio)) \
                and (unique_ratio < 0.8)
            col_type[col] = "categorical" if is_code else "numeric"
            continue
        if pd.api.types.is_object_dtype(s) or pd.api.types.is_string_dtype(s):
            unique_ratio = nunique / max(1, non_null.shape[0])
            is_text = False
            if len(non_null) >= min_non_null_for_text:
                try:
                    avg_len = non_null.astype(str).str.len().mean()
                except Exception:
                    avg_len = 0
                is_text = (unique_ratio > 0.5 and avg_len > 20)
            col_type[col] = "text" if is_text else "categorical"
            continue
        col_type[col] = "unknown"
    return col_type


def _cast(df: pd.DataFrame, col_type: dict[str, str], categories: dict[str, pd.Index]) -> pd.DataFrame:
    """TypeCaster.transform, cell 8."""
    out = df.copy()
    for col, t in col_type.items():
        if col not in out.columns or t in ("id", "all_missing", "constant"):
            continue
        if t == "bool":
            out[col] = out[col].astype("boolean")
        elif t == "numeric":
            out[col] = pd.to_numeric(out[col], errors="coerce").astype("float32")
        elif t == "categorical":
            s = out[col].astype("string")
            out[col] = pd.Categorical(s, categories=categories[col]) if col in categories \
                else s.astype("category")
        elif t == "text":
            out[col] = out[col].astype("string")
    return out


class AuthorPrepare(BaseEstimator, TransformerMixin):
    """Cells 8–20: TypeCaster and FillNans fitted on the training part, then cells 19–20."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorPrepare":
        self.col_type_ = _infer_types(X)
        # TypeCaster.fit keeps the categories of its own cast of the training part.
        self.cast_categories_ = {
            col: X[col].astype("string").astype("category").cat.categories
            for col, t in self.col_type_.items() if t == "categorical"
        }
        train = _cast(X, self.col_type_, self.cast_categories_)
        kinds: dict[str, list[str]] = {k: [] for k in KINDS}
        for col, t in self.col_type_.items():
            kinds[t].append(col)
        self.bool_ = kinds["bool"]
        self.drop_ = [c for c in kinds["all_missing"] + kinds["constant"] if c in train.columns]
        self.medians_: dict[str, float] = {}
        for col in kinds["numeric"]:
            med = pd.to_numeric(train[col], errors="coerce").median(skipna=True)
            self.medians_[col] = 0.0 if pd.isna(med) else float(med)
        self.fill_categories_: dict[str, pd.Index] = {}
        for col in kinds["categorical"]:
            cats = pd.Index(train[col].astype("string").dropna().unique())
            if MISSING not in cats:
                cats = cats.append(pd.Index([MISSING]))
            self.fill_categories_[col] = cats
        self.cat_cols_ = list(kinds["categorical"])
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = _cast(X, self.col_type_, self.cast_categories_).drop(columns=self.drop_)
        for col, med in self.medians_.items():
            df[col] = pd.to_numeric(df[col], errors="coerce").astype("float32")
            df[col] = df[col].fillna(med).astype("float32")
        for col, known in self.fill_categories_.items():
            s = df[col].astype("string").fillna(MISSING)
            df[col] = pd.Categorical(s, categories=known)
        for col in self.bool_:
            df[col] = df[col].astype("boolean").fillna(False).astype("boolean")
        df = df.drop(columns=[ID_COL], errors="ignore")
        for col in self.cat_cols_:
            df[col] = df[col].astype("string")
        return df


class FoldCatBoost(ClassifierMixin, BaseEstimator):
    """Cell 21: one CatBoost per fold, stopped on its fold, test probabilities averaged."""

    def __init__(self, depth: int = 5, l2_leaf_reg: float = 3.0, n_splits: int = 5,
                 fold_seed: int = 42, random_state: int = 42) -> None:
        self.depth = depth
        self.l2_leaf_reg = l2_leaf_reg
        self.n_splits = n_splits
        self.fold_seed = fold_seed
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y: Any) -> "FoldCatBoost":
        y = np.asarray(y).astype(int)
        self.classes_ = np.unique(y)
        self.cat_cols_ = [c for c in X.columns if pd.api.types.is_string_dtype(X[c])]
        skf = StratifiedKFold(n_splits=self.n_splits, shuffle=True, random_state=self.fold_seed)
        self.models_ = []
        for fold, (train_idx, valid_idx) in enumerate(skf.split(X, y), 1):
            train_pool = Pool(X.iloc[train_idx], label=y[train_idx], cat_features=self.cat_cols_)
            valid_pool = Pool(X.iloc[valid_idx], label=y[valid_idx], cat_features=self.cat_cols_)
            model = CatBoostClassifier(
                loss_function="Logloss", eval_metric="AUC", iterations=1000, learning_rate=4e-3,
                depth=self.depth, l2_leaf_reg=self.l2_leaf_reg, random_seed=self.random_state + fold,
                od_type="Iter", od_wait=300, allow_writing_files=False, verbose=0,
                thread_count=N_JOBS,
            )
            model.fit(train_pool, eval_set=valid_pool, use_best_model=True)
            self.models_.append(model)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        test_pool = Pool(X, cat_features=self.cat_cols_)
        positive = np.zeros(len(X), dtype=np.float32)
        for model in self.models_:
            positive += model.predict_proba(test_pool)[:, 1] / self.n_splits
        return np.column_stack([1 - positive, positive])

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
    return Pipeline([("prepare", AuthorPrepare()), ("model", FoldCatBoost())])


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
