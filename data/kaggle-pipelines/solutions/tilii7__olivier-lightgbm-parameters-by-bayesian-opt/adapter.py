"""CES adapter: Kaggle kernel tilii7/olivier-lightgbm-parameters-by-bayesian-opt (E70, full transfer).

home-credit-default-risk: whether a client will have payment difficulties. The script's
model re-expressed as a scikit-learn Pipeline; the script is not executed. Line numbers
are those of original/olivier-lightgbm-parameters-by-bayesian-opt.py.

  frame    — build_model_input (lines 25–189), the author's code as written:
             bureau_balance one-hot STATUS, rows per bureau credit, means per credit
             ("avg_buro_", lines 26–44); bureau one-hot CREDIT_ACTIVE/CURRENCY/TYPE,
             merged with those means, SK_ID_BUREAU replaced by the client's count of
             credits, means per client (lines 46–80); previous_application one-hot of
             every text column, SK_ID_PREV as a count, means (lines 82–109);
             POS_CASH_balance one-hot status, count, means (lines 111–125);
             credit_card_balance likewise, "cc_bal_" (lines 127–146); installments
             count and means, "inst_" (lines 148–154); then the application table
             left-merged with the five in this order, with pandas' _x/_y suffixes where
             names collide (lines 171–184). These are the author's data, not fitted to
             the split, so they are columns of the frame; MSS disturbs the competition's
             own columns (20.10/4).
  encode   — text columns of the application as pd.factorize codes fitted on the
             training data, the test mapped through the same index, unseen -1
             (lines 165–169); SK_ID_CURR is not a feature (line 199).
  model    — train_model (lines 192–252): StratifiedKFold(5, shuffle, random_state
             1001, line 362) over the training part; in each fold an LGBMClassifier
             (lr 0.03, 34 leaves, depth 8, colsample_bytree 0.9497036, subsample
             0.8715623, reg_alpha 0.041545473, reg_lambda 0.0735294, min_split_gain
             0.0222415, min_child_weight 39.3259775, up to 10000 trees) with eval_set
             [(fold train), (fold valid)], eval_metric auc, stopping after 100 rounds;
             the test score is the mean over the five folds of predict_proba at the
             best iteration (lines 230–232).

Seeds: the author's only seed is the fold shuffle (1001); the model seed takes its place.
LightGBM's own seeds are left at their defaults, as in the script (subsample without
subsample_freq draws no bags; colsample uses LightGBM's default feature_fraction_seed).
deterministic and force_col_wise only fix LightGBM's threading so that a repeat with the
same seed gives the same predictions.

Behaviour on today's libraries (20.10/7), the same as the E71 check gives the original:
text columns read as object (pandas 3 would read str and the author's dtype == 'object'
test would miss them); group means take numeric columns only, which is what the author's
pandas did; LightGBM 4 takes early stopping and logging as callbacks and refuses JSON
characters in feature names ("Spouse, partner"), so it gets the same columns as a bare
matrix; `silent` is gone from LightGBM 4 and had no effect on the model.

Side tables are read only for the clients of the frame (bureau_balance for their
bureau credits): per-client means do not change; a one-hot column of a category none of
them has would be all zeros and is absent.

Not carried over: out-of-fold AUC prints and the OOF file (lines 230, 240–250, 365–371),
feature importances and plots (lines 234–238, 256–354, 372–377), submission file.

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
ROC AUC, predictions are labels at the training part's class share (20.10/5).

Data: the competition's training frame as check-data built it (E65) with the author's
side-table features, cached as <data_dir>/frame.parquet on first load.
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

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "tilii7/olivier-lightgbm-parameters-by-bayesian-opt"
COMPETITION = "home-credit-default-risk"
TASK = "binary"
TARGET = "TARGET"
METRIC = "roc_auc"
MSS_COLUMNS = ("DAYS_BIRTH", "DAYS_ID_PUBLISH", "DAYS_EMPLOYED")  # 20.10/4
# The LightGBM settings live inside the fold wrapper; mpfi moves them by name (PPS).
MODEL_PARAMS = ("max_depth", "num_leaves")
SPLIT_SEED = kaggle.SPLIT_SEED
KEY = "SK_ID_CURR"
AUTHOR_SEED = 1001

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))


def _read_where(path: Path, column: str, keep: set[int]) -> pd.DataFrame:
    with pd.option_context("future.infer_string", False):
        parts = [
            chunk[chunk[column].isin(keep)]
            for chunk in pd.read_csv(path, chunksize=1_000_000, low_memory=False)
        ]
        return pd.concat(parts, ignore_index=True)


def _side_tables(folder: Path, clients: set[int]) -> list[pd.DataFrame]:
    """Lines 26–150 on the clients' rows; returns the five per-client tables in merge order."""
    buro = _read_where(folder / "bureau.csv", KEY, clients)
    buro_bal = _read_where(folder / "bureau_balance.csv", "SK_ID_BUREAU", set(buro["SK_ID_BUREAU"]))

    buro_bal = pd.concat(
        [buro_bal, pd.get_dummies(buro_bal.STATUS, prefix='buro_bal_status')], axis=1
    ).drop('STATUS', axis=1)
    buro_counts = buro_bal[['SK_ID_BUREAU', 'MONTHS_BALANCE']].groupby('SK_ID_BUREAU').count()
    buro_bal['buro_count'] = buro_bal['SK_ID_BUREAU'].map(buro_counts['MONTHS_BALANCE'])
    avg_buro_bal = buro_bal.groupby('SK_ID_BUREAU').mean()
    avg_buro_bal.columns = ['avg_buro_' + f_ for f_ in avg_buro_bal.columns]
    del buro_bal

    buro_full = pd.concat(
        [buro, pd.get_dummies(buro.CREDIT_ACTIVE, prefix='ca_'),
         pd.get_dummies(buro.CREDIT_CURRENCY, prefix='cu_'),
         pd.get_dummies(buro.CREDIT_TYPE, prefix='ty_')],
        axis=1)
    buro_full = buro_full.merge(
        right=avg_buro_bal.reset_index(), how='left', on='SK_ID_BUREAU', suffixes=('', '_bur_bal'))
    nb_bureau_per_curr = buro_full[['SK_ID_CURR', 'SK_ID_BUREAU']].groupby('SK_ID_CURR').count()
    buro_full['SK_ID_BUREAU'] = buro_full['SK_ID_CURR'].map(nb_bureau_per_curr['SK_ID_BUREAU'])
    avg_buro = buro_full.groupby('SK_ID_CURR').mean(numeric_only=True)
    del buro, buro_full

    prev = _read_where(folder / "previous_application.csv", KEY, clients)
    prev_cat_features = [f_ for f_ in prev.columns if prev[f_].dtype == 'object']
    prev_dum = pd.DataFrame()
    for f_ in prev_cat_features:
        prev_dum = pd.concat([prev_dum, pd.get_dummies(prev[f_], prefix=f_).astype(np.uint8)], axis=1)
    prev = pd.concat([prev, prev_dum], axis=1)
    nb_prev_per_curr = prev[['SK_ID_CURR', 'SK_ID_PREV']].groupby('SK_ID_CURR').count()
    prev['SK_ID_PREV'] = prev['SK_ID_CURR'].map(nb_prev_per_curr['SK_ID_PREV'])
    avg_prev = prev.groupby('SK_ID_CURR').mean(numeric_only=True)
    del prev, prev_dum

    pos = _read_where(folder / "POS_CASH_balance.csv", KEY, clients)
    pos = pd.concat([pos, pd.get_dummies(pos['NAME_CONTRACT_STATUS'])], axis=1)
    nb_prevs = pos[['SK_ID_CURR', 'SK_ID_PREV']].groupby('SK_ID_CURR').count()
    pos['SK_ID_PREV'] = pos['SK_ID_CURR'].map(nb_prevs['SK_ID_PREV'])
    avg_pos = pos.groupby('SK_ID_CURR').mean(numeric_only=True)
    del pos

    cc_bal = _read_where(folder / "credit_card_balance.csv", KEY, clients)
    cc_bal = pd.concat(
        [cc_bal, pd.get_dummies(cc_bal['NAME_CONTRACT_STATUS'], prefix='cc_bal_status_')], axis=1)
    nb_prevs = cc_bal[['SK_ID_CURR', 'SK_ID_PREV']].groupby('SK_ID_CURR').count()
    cc_bal['SK_ID_PREV'] = cc_bal['SK_ID_CURR'].map(nb_prevs['SK_ID_PREV'])
    avg_cc_bal = cc_bal.groupby('SK_ID_CURR').mean(numeric_only=True)
    avg_cc_bal.columns = ['cc_bal_' + f_ for f_ in avg_cc_bal.columns]
    del cc_bal

    inst = _read_where(folder / "installments_payments.csv", KEY, clients)
    nb_prevs = inst[['SK_ID_CURR', 'SK_ID_PREV']].groupby('SK_ID_CURR').count()
    inst['SK_ID_PREV'] = inst['SK_ID_CURR'].map(nb_prevs['SK_ID_PREV'])
    avg_inst = inst.groupby('SK_ID_CURR').mean()
    avg_inst.columns = ['inst_' + f_ for f_ in avg_inst.columns]
    return [avg_buro, avg_prev, avg_pos, avg_cc_bal, avg_inst]


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    folder = Path(kaggle.frame_cli.DATA_DIR) / COMPETITION / "data"
    for table in _side_tables(folder, set(frame[KEY])):
        frame = frame.merge(right=table.reset_index(), how='left', on=KEY)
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


class FoldAveragedLightGBM(ClassifierMixin, BaseEstimator):
    """train_model: one early-stopped LGBMClassifier per stratified fold, test scores averaged."""

    def __init__(self, n_splits: int = 5, random_state: int = AUTHOR_SEED,
                 stopping_rounds: int = 100, max_depth: int = 8, num_leaves: int = 34) -> None:
        self.n_splits = n_splits
        self.random_state = random_state
        self.stopping_rounds = stopping_rounds
        self.max_depth = max_depth
        self.num_leaves = num_leaves

    def _classifier(self) -> lgb.LGBMClassifier:
        return lgb.LGBMClassifier(
            n_jobs=N_JOBS, n_estimators=10000, learning_rate=0.03, num_leaves=self.num_leaves,
            colsample_bytree=0.9497036, subsample=0.8715623, max_depth=self.max_depth,
            reg_alpha=0.041545473, reg_lambda=0.0735294, min_split_gain=0.0222415,
            min_child_weight=39.3259775, verbose=-1, deterministic=True, force_col_wise=True,
        )

    def fit(self, X: pd.DataFrame, y: Any) -> "FoldAveragedLightGBM":
        y = pd.Series(np.asarray(y))
        self.classes_ = np.unique(y)
        X = np.asarray(X, dtype=float)
        folds = StratifiedKFold(n_splits=self.n_splits, shuffle=True, random_state=self.random_state)
        self.models_ = []
        for trn_idx, val_idx in folds.split(X, y):
            trn_x, trn_y = X[trn_idx], y.iloc[trn_idx]
            val_x, val_y = X[val_idx], y.iloc[val_idx]
            clf = self._classifier()
            clf.fit(trn_x, trn_y, eval_set=[(trn_x, trn_y), (val_x, val_y)], eval_metric='auc',
                    callbacks=[lgb.early_stopping(self.stopping_rounds, verbose=False)])
            self.models_.append(clf)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        positive = np.zeros(len(X))
        for clf in self.models_:
            positive += clf.predict_proba(X, num_iteration=clf.best_iteration_)[:, 1] / self.n_splits
        return np.column_stack([1 - positive, positive])

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.classes_[(self.predict_proba(X)[:, 1] >= 0.5).astype(int)]


def build_pipeline() -> Pipeline:
    return Pipeline([("encode", Factorize()), ("model", FoldAveragedLightGBM())])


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
