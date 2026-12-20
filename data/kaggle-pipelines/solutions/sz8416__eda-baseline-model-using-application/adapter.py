"""CES adapter: Kaggle kernel sz8416/eda-baseline-model-using-application (E70, 03.11.2026).

home-credit-default-risk: whether a client will have payment difficulties. The
notebook's model re-expressed as a scikit-learn Pipeline; the notebook is not executed.
Cell numbers are those of the .ipynb.

  features — the author's features over the application table, each part on its own as
             the author treats application_train and application_test apart (cells 74–86):
             TERM = AMT_CREDIT / AMT_ANNUITY; OVER_EXPECT_CREDIT = AMT_CREDIT >
             AMT_GOODS_PRICE as 0/1; MEAN_ and TOTAL_BUILDING_SCORE_AVG = row mean and sum
             of columns iloc[:, 44:58]; FLAG_DOCUMENT_TOTAL = row sum of iloc[:, 96:116];
             AMT_REQ_CREDIT_BUREAU_TOTAL = row sum of iloc[:, 116:122]; the BIRTH_EMPLOTED
             and BIRTH_REGISTRATION intervals; cell 86 recomputes the building scores (same
             values), then INCOME_PER_FAMILY_MEMBER, SEASON_REMAINING, RATIO_INCOME_GOODS,
             CHILDREN_RATIO; text columns label encoded (gaps → 'NULL') by a LabelEncoder
             fitted on each part apart (label_encoder, cell 86), so a holdout lacking a
             category (CODE_GENDER XNA) gets shifted codes — kept. The column positions
             are the author's: in application_train TARGET is column 1, in the test file
             there is none, so the same iloc slices pick other columns in the holdout (the
             building score takes BASEMENTAREA_AVG…APARTMENTS_MODE instead of
             APARTMENTS_AVG…NONLIVINGAREA_AVG, the document count FLAG_DOCUMENT_3…21 and
             AMT_REQ_CREDIT_BUREAU_HOUR, the enquiry total five AMT_REQ columns and TERM) —
             kept: the training part is sliced as if TARGET were still at position 1.
             Like mlisovyi/lightgbm-hyperparameter-optimisation-lb-0-761, the step sees
             every row at once — the training part first, the holdout after
             (`first_part` rows); no target is read. SK_ID_CURR dropped (cell 89).
  model    — five LightGBM boosters, one per StratifiedKFold fold without shuffling
             (cell 90; its random_state 6 does nothing without shuffle), each lgb.train
             with application binary, up to 4000 iterations, lr 0.05, 24 leaves,
             feature_fraction 0.8, bagging_fraction 0.9 (no bagging_freq, so no bags),
             lambda_l1 0.1, lambda_l2 0.1, min_split_gain 0.01, max_depth 7,
             min_child_weight 40, metric AUC, stopping after 100 rounds without gain on the
             fold's validation part, the label-encoded text columns as categorical
             features (cell 91); the prediction is the mean of the five boosters at their
             best iteration (cell 91, sub_preds).

The author gives LightGBM no seed (its default seeds make the run fixed); feature_fraction
draws columns, so the booster is seeded with the run's model seed (decision 01.11a), the
original with seed 0 (author run) and 1 (noise run). The categorical features are the
application table's text columns present in the frame (the author's dtype == object test
on the training part finds exactly these). The training set is not passed to lgb.train
among valid_sets: it only printed its AUC, and LightGBM 4 never stops on it.

Not carried over: reading the side tables and EDA (cells 5–62: never used by the model),
feature_type_split and its printout (cells 66–67, the lists feed only the imputation that
the author commented out, cell 71), the MICEImputer import (cell 64, removed from
scikit-learn; nothing uses it), feature importance plot (cell 93), submission (cell 95).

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
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "sz8416/eda-baseline-model-using-application"
COMPETITION = "home-credit-default-risk"
TASK = "binary"
TARGET = "TARGET"
METRIC = "roc_auc"
MSS_COLUMNS = ("DAYS_BIRTH", "DAYS_ID_PUBLISH", "DAYS_EMPLOYED")  # 20.10/4
# The LightGBM settings live inside the wrapper; mpfi moves them by name (PPS).
MODEL_PARAMS = ("num_leaves", "max_depth")
SPLIT_SEED = kaggle.SPLIT_SEED
KEY = "SK_ID_CURR"

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))
TEXT_COLUMNS = (
    "NAME_CONTRACT_TYPE", "CODE_GENDER", "FLAG_OWN_CAR", "FLAG_OWN_REALTY", "NAME_TYPE_SUITE",
    "NAME_INCOME_TYPE", "NAME_EDUCATION_TYPE", "NAME_FAMILY_STATUS", "NAME_HOUSING_TYPE",
    "OCCUPATION_TYPE", "WEEKDAY_APPR_PROCESS_START", "ORGANIZATION_TYPE", "FONDKAPREMONT_MODE",
    "HOUSETYPE_MODE", "WALLSMATERIAL_MODE", "EMERGENCYSTATE_MODE",
)


def _author_features(df: pd.DataFrame, shift: int) -> pd.DataFrame:
    """Cells 74–86 on one part; `shift` 1 slices as if TARGET stood at position 1."""
    def cols(a: int, b: int) -> pd.DataFrame:
        return df.iloc[:, a - shift:b - shift]

    df['TERM'] = df.AMT_CREDIT / df.AMT_ANNUITY
    df['OVER_EXPECT_CREDIT'] = (df.AMT_CREDIT > df.AMT_GOODS_PRICE).map({False: 0, True: 1})
    df['MEAN_BUILDING_SCORE_AVG'] = cols(44, 58).mean(skipna=True, axis=1)
    df['TOTAL_BUILDING_SCORE_AVG'] = cols(44, 58).sum(skipna=True, axis=1)
    df['FLAG_DOCUMENT_TOTAL'] = cols(96, 116).sum(axis=1)
    df['AMT_REQ_CREDIT_BUREAU_TOTAL'] = cols(116, 122).sum(axis=1)
    df['BIRTH_EMPLOTED_INTERVEL'] = df.DAYS_EMPLOYED - df.DAYS_BIRTH
    df['BIRTH_REGISTRATION_INTERVEL'] = df.DAYS_REGISTRATION - df.DAYS_BIRTH
    df['MEAN_BUILDING_SCORE_AVG'] = cols(44, 58).mean(skipna=True, axis=1)
    df['TOTAL_BUILDING_SCORE_AVG'] = cols(44, 58).sum(skipna=True, axis=1)
    df['INCOME_PER_FAMILY_MEMBER'] = df.AMT_INCOME_TOTAL / df.CNT_FAM_MEMBERS
    df['SEASON_REMAINING'] = df.AMT_INCOME_TOTAL / 4 - df.AMT_ANNUITY
    df['RATIO_INCOME_GOODS'] = df.AMT_INCOME_TOTAL - df.AMT_GOODS_PRICE
    df['CHILDREN_RATIO'] = df['CNT_CHILDREN'] / df['CNT_FAM_MEMBERS']
    for feat in df.columns[df.dtypes == 'object']:
        df[feat] = LabelEncoder().fit_transform(df[feat].fillna('NULL'))
    return df


class AuthorFeatures(BaseEstimator, TransformerMixin):
    """Cells 74–89 over every row; the training part and the holdout are processed apart."""

    def __init__(self, first_part: int = 0) -> None:
        self.first_part = first_part

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorFeatures":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.astype({c: object for c in X.columns if pd.api.types.is_string_dtype(X[c])})
        cut = self.first_part or len(X)
        parts = [_author_features(X.iloc[:cut].copy(), shift=1)]
        if cut < len(X):
            parts.append(_author_features(X.iloc[cut:].copy(), shift=0))
        return pd.concat(parts).drop(columns=[KEY], errors="ignore")


PARAMS = {
    'application': 'binary', 'num_iterations': 4000, 'learning_rate': 0.05,
    'feature_fraction': 0.8, 'bagging_fraction': 0.9, 'lambda_l1': 0.1, 'lambda_l2': 0.1,
    'min_split_gain': 0.01, 'early_stopping_round': 100, 'min_child_weight': 40,
    'metric': 'auc',
}


class FoldAveragedLightGBM(ClassifierMixin, BaseEstimator):
    """Cells 90–91: a booster per unshuffled stratified fold, predictions averaged."""

    def __init__(self, n_splits: int = 5, num_leaves: int = 24, max_depth: int = 7,
                 random_state: int = 0) -> None:
        self.n_splits = n_splits
        self.num_leaves = num_leaves
        self.max_depth = max_depth
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y: Any) -> "FoldAveragedLightGBM":
        y = pd.Series(np.asarray(y))
        self.classes_ = np.unique(y)
        X = X.reset_index(drop=True)
        categorical = [c for c in TEXT_COLUMNS if c in X.columns]
        params = {**PARAMS, 'num_leaves': self.num_leaves, 'max_depth': self.max_depth,
                  'seed': self.random_state, 'num_threads': N_JOBS, 'deterministic': True,
                  'verbose': -1}
        self.boosters_ = []
        for trn_idx, val_idx in StratifiedKFold(n_splits=self.n_splits).split(X, y):
            train_data = lgb.Dataset(data=X.iloc[trn_idx], label=y[trn_idx],
                                     categorical_feature=categorical)
            valid_data = lgb.Dataset(data=X.iloc[val_idx], label=y[val_idx])
            self.boosters_.append(lgb.train(params, train_data, valid_sets=[valid_data]))
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        positive = np.zeros(len(X))
        for booster in self.boosters_:
            positive += booster.predict(X, num_iteration=booster.best_iteration) / self.n_splits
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
    return Pipeline([("features", AuthorFeatures()), ("model", FoldAveragedLightGBM())])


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
