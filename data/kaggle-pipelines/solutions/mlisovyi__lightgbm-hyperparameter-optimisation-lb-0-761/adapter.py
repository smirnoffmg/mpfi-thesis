"""CES adapter: Kaggle kernel mlisovyi/lightgbm-hyperparameter-optimisation-lb-0-761 (E70, 01.11.2026).

home-credit-default-risk: whether a client will have payment difficulties. The
notebook's final model re-expressed as a scikit-learn Pipeline; the notebook is not
executed. Cell numbers are those of the .ipynb.

  features — the author's code over the application table, each part on its own as the
             author treats application_train and application_test apart: reduce_mem_usage
             (cells 3–4: integers to the narrowest int, floats to float16/float32 by the
             part's own min and max, text to category); DAYS_EMPLOYED 365243 → NaN in the
             training part only (cell 7, the author never does it to the test file — kept);
             the EXT_SOURCE ratio and gap features and CREDIT_LENGTH (cells 9–10);
             pd.get_dummies of both parts and only the columns common to them kept
             (cat_to_dummy, cell 12), so a category the holdout lacks (CODE_GENDER XNA,
             NAME_INCOME_TYPE Businessman, Maternity leave) loses its column; SK_ID_CURR
             dropped (cell 17). Like skooch/xgboost, the step sees every row at once — the
             training part first, the holdout after (`first_part` rows) — because the
             column set of cell 12 depends on both; no target is read.
  model    — LGBMClassifier (cells 26, 29, 39): max_depth -1, metric None, up to 5000
             trees, the hard-coded opt_parameters (colsample_bytree 0.9234,
             min_child_samples 399, min_child_weight 0.1, num_leaves 13, reg_alpha 2,
             reg_lambda 5, subsample 0.855 — no bagging, as subsample_freq stays 0),
             learning rate 0.1·0.995^iter, floored at 1e-3 (cell 21); trained on the rows
             left after the outlier filter of cell 6 (AMT_INCOME_TOTAL ≠ 1.17e8,
             AMT_REQ_CREDIT_BUREAU_QRT ≠ 261, OBS_30_CNT_SOCIAL_CIRCLE < 300, which also
             drops its gaps), split 80/20 stratified with random_state 314 (cell 19); the
             20 % stops training after 30 rounds without gain in AUC (cell 23).

The filter of cell 6 runs after reduce_mem_usage and before get_dummies; category dtypes
keep their categories when rows go, so filtering inside the model's fit gives the same
columns and rows. The author's seed is random_state 314 of the model; here the run's model
seed is the model's random_state, the split for early stopping stays at 314. LightGBM 4
refuses JSON characters in feature names, which the one-hot columns carry ("Spouse,
partner"); the model gets a bare float matrix with the same columns in order. `silent` of
LightGBM 2 is now verbose -1; n_jobs is CES_N_JOBS (the author's 4).

Not carried over: the random search (cells 25–28, commented out by the author, its result
hard-coded in cell 29), the cat_to_int and undersampling alternatives (cells 13, 15, 17,
commented out), the scale_pos_weight grid search (cells 31–33, 37: printed only, the final
model keeps the default weight 1), feature importance (cell 41), application_test and the
submission (cells 4, 43), plots and the input listing (cell 1).

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
ROC AUC, predictions are labels at the training part's class share (20.10/5).

Data: the competition's training frame as check-data built it (E65), application table
only, cached as <data_dir>/frame.parquet on first load.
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

NAME = "mlisovyi/lightgbm-hyperparameter-optimisation-lb-0-761"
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
OPT_PARAMETERS = {"colsample_bytree": 0.9234, "min_child_weight": 0.1, "reg_alpha": 2,
                  "reg_lambda": 5, "subsample": 0.855}


def _reduce_mem_usage(df: pd.DataFrame) -> pd.DataFrame:
    for col in df.columns:
        col_type = df[col].dtype
        if pd.api.types.is_numeric_dtype(col_type):
            c_min = df[col].min()
            c_max = df[col].max()
            if str(col_type)[:3] == 'int':
                if c_min > np.iinfo(np.int8).min and c_max < np.iinfo(np.int8).max:
                    df[col] = df[col].astype(np.int8)
                elif c_min > np.iinfo(np.int16).min and c_max < np.iinfo(np.int16).max:
                    df[col] = df[col].astype(np.int16)
                elif c_min > np.iinfo(np.int32).min and c_max < np.iinfo(np.int32).max:
                    df[col] = df[col].astype(np.int32)
                elif c_min > np.iinfo(np.int64).min and c_max < np.iinfo(np.int64).max:
                    df[col] = df[col].astype(np.int64)
            else:
                if c_min > np.finfo(np.float16).min and c_max < np.finfo(np.float16).max:
                    df[col] = df[col].astype(np.float16)
                elif c_min > np.finfo(np.float32).min and c_max < np.finfo(np.float32).max:
                    df[col] = df[col].astype(np.float32)
                else:
                    df[col] = df[col].astype(np.float64)
        else:
            df[col] = df[col].astype('category')
    return df


def _feat_ext_source(df: pd.DataFrame) -> pd.DataFrame:
    x1 = df['EXT_SOURCE_1'].fillna(-1) + 1e-1
    x2 = df['EXT_SOURCE_2'].fillna(-1) + 1e-1
    x3 = df['EXT_SOURCE_3'].fillna(-1) + 1e-1
    df['EXT_SOURCE_1over2_NAminus1_Add0.1'] = x1 / x2
    df['EXT_SOURCE_2over1_NAminus1_Add0.1'] = x2 / x1
    df['EXT_SOURCE_1over3_NAminus1_Add0.1'] = x1 / x3
    df['EXT_SOURCE_3over1_NAminus1_Add0.1'] = x3 / x1
    df['EXT_SOURCE_2over3_NAminus1_Add0.1'] = x2 / x3
    df['EXT_SOURCE_3over2_NAminus1_Add0.1'] = x3 / x2
    df['EXT_SOURCE_na1_2'] = (df['EXT_SOURCE_1'].isnull()) * (df['EXT_SOURCE_2'].fillna(0))
    df['EXT_SOURCE_na1_3'] = (df['EXT_SOURCE_1'].isnull()) * (df['EXT_SOURCE_3'].fillna(0))
    df['EXT_SOURCE_na2_1'] = (df['EXT_SOURCE_2'].isnull()) * (df['EXT_SOURCE_1'].fillna(0))
    df['EXT_SOURCE_na2_3'] = (df['EXT_SOURCE_2'].isnull()) * (df['EXT_SOURCE_3'].fillna(0))
    df['EXT_SOURCE_na3_1'] = (df['EXT_SOURCE_3'].isnull()) * (df['EXT_SOURCE_1'].fillna(0))
    df['EXT_SOURCE_na3_2'] = (df['EXT_SOURCE_3'].isnull()) * (df['EXT_SOURCE_2'].fillna(0))
    df['CREDIT_LENGTH'] = df['AMT_CREDIT'] / df['AMT_ANNUITY']
    return df


def _cat_to_dummy(train: pd.DataFrame, test: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Cell 12 as written, including its second loop dropping `i` where it means `j`."""
    train_d = pd.get_dummies(train, drop_first=False)
    test_d = pd.get_dummies(test, drop_first=False)
    i = None
    for i in train_d.columns:
        if i not in test_d.columns:
            train_d = train_d.drop(i, axis=1)
    for j in test_d.columns:
        if j not in train_d.columns:
            test_d = test_d.drop(i, axis=1)
    return train_d, test_d


class AuthorFeatures(BaseEstimator, TransformerMixin):
    """Cells 3–17 over every row; the training part and the holdout are processed apart."""

    def __init__(self, first_part: int = 0) -> None:
        self.first_part = first_part

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorFeatures":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        cut = self.first_part or len(X)
        train = _reduce_mem_usage(X.iloc[:cut].copy())
        train['DAYS_EMPLOYED'] = train['DAYS_EMPLOYED'].apply(lambda x: x if x != 365243 else np.nan)
        train = _feat_ext_source(train)
        if cut < len(X):
            test = _feat_ext_source(_reduce_mem_usage(X.iloc[cut:].copy()))
            train, test = _cat_to_dummy(train, test)
            train = pd.concat([train, test[train.columns]])
        else:
            train = pd.get_dummies(train, drop_first=False)
        return train.drop(columns=[KEY], errors="ignore")


def _learning_rate_010_decay_power_0995(current_iter: int) -> float:
    lr = 0.1 * np.power(.995, current_iter)
    return lr if lr > 1e-3 else 1e-3


class EarlyStoppedLightGBM(ClassifierMixin, BaseEstimator):
    """Cells 6, 19, 23, 39: outlier filter, 80/20 split, early stopping on its 20 %."""

    def __init__(self, num_leaves: int = 13, min_child_samples: int = 399,
                 stopping_rounds: int = 30, valid_seed: int = 314, random_state: int = 314) -> None:
        self.num_leaves = num_leaves
        self.min_child_samples = min_child_samples
        self.stopping_rounds = stopping_rounds
        self.valid_seed = valid_seed
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y: Any) -> "EarlyStoppedLightGBM":
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        keep = ((X['AMT_INCOME_TOTAL'] != 1.170000e+08) & (X['AMT_REQ_CREDIT_BUREAU_QRT'] != 261)
                & (X['OBS_30_CNT_SOCIAL_CIRCLE'] < 300)).to_numpy()
        X_rus, y_rus = np.asarray(X[keep], dtype=float), y[keep]
        X_train, X_test, y_train, y_test = train_test_split(
            X_rus, y_rus, test_size=0.20, random_state=self.valid_seed, stratify=y_rus
        )
        self.model_ = lgb.LGBMClassifier(
            max_depth=-1, random_state=self.random_state, metric='None', n_jobs=N_JOBS,
            n_estimators=5000, num_leaves=self.num_leaves,
            min_child_samples=self.min_child_samples, verbose=-1, **OPT_PARAMETERS,
        )
        self.model_.fit(
            X_train, y_train, eval_set=[(X_test, y_test)], eval_names=['valid'],
            eval_metric='auc',
            callbacks=[lgb.early_stopping(self.stopping_rounds, verbose=False),
                       lgb.reset_parameter(learning_rate=_learning_rate_010_decay_power_0995)],
        )
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return self.model_.predict_proba(np.asarray(X, dtype=float))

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
    return Pipeline([("features", AuthorFeatures()), ("model", EarlyStoppedLightGBM())])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    train, held = frame.loc[~test], frame.loc[test]
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    if "features" in pipeline.named_steps:
        pipeline.set_params(features__first_part=len(train))
    prepare, model = pipeline[:-1], pipeline.steps[-1][1]
    features = prepare.fit_transform(pd.concat([train, held]).drop(columns=[TARGET]))
    model.fit(features.iloc[:len(train)], train[TARGET].to_numpy())
    probabilities = model.predict_proba(features.iloc[len(train):])[:, 1]
    metric = roc_auc_score(held[TARGET], probabilities)
    labels = kaggle.labels_at_share(probabilities, float(train[TARGET].mean()))
    return RunResult(float(metric), held.index.to_numpy(), labels)
