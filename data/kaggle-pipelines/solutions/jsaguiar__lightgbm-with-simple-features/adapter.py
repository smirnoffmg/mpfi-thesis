"""CES adapter: Kaggle kernel jsaguiar/lightgbm-with-simple-features (E70, 05.11.2026).

home-credit-default-risk: whether a client will have payment difficulties. The author's
script re-expressed as a scikit-learn Pipeline; the script is not executed. Line numbers
are those of original/lightgbm-with-simple-features.py.

  frame    — application_train joined with the author's per-client aggregates of the side
             tables, each built by the author's function as written: bureau with
             bureau_balance ("BURO_", "ACTIVE_", "CLOSED_"; lines 73–129), previous
             applications ("PREV_", "APPROVED_", "REFUSED_"; 131–175), POS_CASH ("POS_";
             177–196), installments ("INSTAL_"; 198–229) and credit cards ("CC_"; 231–244),
             joined in the order of main() (lines 319–351). They take min, max, mean, sum,
             var, nunique and counts over each client's own rows, with one-hot columns of
             the side tables' text columns; no target and nothing fitted, so they are
             columns of the frame (as in the accepted shivamb adapter of this competition);
             MSS disturbs the competition's own columns (20.10/4). The side tables are read
             only for the clients of the frame (bureau_balance: for their bureau credits),
             as the E71 original reads them (original-env/build_inputs.py).
  features — application_train_test (lines 45–71) over the training part and the holdout
             together, as the author concatenates train and test: drop CODE_GENDER 'XNA'
             rows, pd.factorize of CODE_GENDER, FLAG_OWN_CAR, FLAG_OWN_REALTY, one-hot of the
             other text columns (no NaN column), DAYS_EMPLOYED 365243 → NaN and five ratios;
             the frame's side columns follow in their order. Features are every column but
             SK_ID_CURR (line 263).
  model    — LGBMClassifier with the parameters the author took from the Tilii kernel
             (lines 246, 268–284: 10000 trees, lr 0.02, 34 leaves, depth 8, colsample_bytree
             0.9497036, subsample 0.8715623, reg_alpha 0.041545473, reg_lambda 0.0735294,
             min_split_gain 0.0222415, min_child_weight 39.3259775), fitted on each of 10
             KFold folds (shuffle, random_state 1001; lines 255–258, 265–267), stopping after 200
             rounds without a better AUC on the fold's validation rows; the holdout score is
             the mean of the ten folds' probabilities at their best iteration, summed in fold
             order (line 289).

Behaviour on today's libraries (20.10/7), the same patches as the E71 original: text
columns are object columns, as pandas read them in 2018 (pandas 3 reads them as str and
the author's dtype == 'object' test would one-hot nothing); get_dummies gives uint8, its
default before pandas 2 (bool min/max joined with missing clients become object columns
LightGBM refuses); replace(365243, np.nan, inplace=True) on a selected column is a no-op
under pandas 3 Copy-on-Write, so the replacement is assigned back; early stopping is a
LightGBM 4 callback; LightGBM gets a bare matrix (it refuses JSON characters in feature
names, which the one-hot columns carry), the same columns in the same order.

Not carried over: out-of-fold scores and the printed AUC (lines 287–288, 296, 299), feature
importance and its plot (lines 291–295, 305, 308–316), the submission file (lines 300–304).

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
ROC AUC, predictions are labels at the training part's class share (20.10/5).

Data: the competition's training frame as check-data built it (E65) with the author's
side-table aggregates, cached as <data_dir>/frame.parquet on first load.
"""

import gc
import os
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, early_stopping
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "jsaguiar/lightgbm-with-simple-features"
COMPETITION = "home-credit-default-risk"
TASK = "binary"
TARGET = "TARGET"
METRIC = "roc_auc"
MSS_COLUMNS = ("DAYS_BIRTH", "DAYS_ID_PUBLISH", "DAYS_EMPLOYED")  # 20.10/4
# The LightGBM settings live inside the fold wrapper; mpfi moves them by name (PPS).
MODEL_PARAMS = ("max_depth", "num_leaves")
SPLIT_SEED = kaggle.SPLIT_SEED
KEY = "SK_ID_CURR"
# The first column bureau_and_balance makes; the frame's side columns start here.
FIRST_SIDE = "BURO_DAYS_CREDIT_MIN"

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))
CLIENT_TABLES = ("previous_application", "POS_CASH_balance", "installments_payments",
                 "credit_card_balance")


# --- the author's side-table functions (lines 37–244), reading from `folder` -------------

def one_hot_encoder(df: pd.DataFrame, nan_as_category: bool = True) -> tuple[pd.DataFrame, list[str]]:
    original_columns = list(df.columns)
    categorical_columns = [col for col in df.columns if df[col].dtype == 'object']
    df = pd.get_dummies(df, columns=categorical_columns, dummy_na=nan_as_category, dtype=np.uint8)
    new_columns = [c for c in df.columns if c not in original_columns]
    return df, new_columns


def bureau_and_balance(folder: Path, nan_as_category: bool = True) -> pd.DataFrame:
    bureau = pd.read_csv(folder / 'bureau.csv')
    bb = pd.read_csv(folder / 'bureau_balance.csv')
    bb, bb_cat = one_hot_encoder(bb, nan_as_category)
    bureau, bureau_cat = one_hot_encoder(bureau, nan_as_category)
    bb_aggregations: dict[str, list[str]] = {'MONTHS_BALANCE': ['min', 'max', 'size']}
    for col in bb_cat:
        bb_aggregations[col] = ['mean']
    bb_agg = bb.groupby('SK_ID_BUREAU').agg(bb_aggregations)
    bb_agg.columns = pd.Index([e[0] + "_" + e[1].upper() for e in bb_agg.columns.tolist()])
    bureau = bureau.join(bb_agg, how='left', on='SK_ID_BUREAU')
    bureau.drop(['SK_ID_BUREAU'], axis=1, inplace=True)
    del bb, bb_agg
    gc.collect()
    num_aggregations = {
        'DAYS_CREDIT': ['min', 'max', 'mean', 'var'],
        'DAYS_CREDIT_ENDDATE': ['min', 'max', 'mean'],
        'DAYS_CREDIT_UPDATE': ['mean'],
        'CREDIT_DAY_OVERDUE': ['max', 'mean'],
        'AMT_CREDIT_MAX_OVERDUE': ['mean'],
        'AMT_CREDIT_SUM': ['max', 'mean', 'sum'],
        'AMT_CREDIT_SUM_DEBT': ['max', 'mean', 'sum'],
        'AMT_CREDIT_SUM_OVERDUE': ['mean'],
        'AMT_CREDIT_SUM_LIMIT': ['mean', 'sum'],
        'AMT_ANNUITY': ['max', 'mean'],
        'CNT_CREDIT_PROLONG': ['sum'],
        'MONTHS_BALANCE_MIN': ['min'],
        'MONTHS_BALANCE_MAX': ['max'],
        'MONTHS_BALANCE_SIZE': ['mean', 'sum']
    }
    cat_aggregations: dict[str, list[str]] = {}
    for cat in bureau_cat:
        cat_aggregations[cat] = ['mean']
    for cat in bb_cat:
        cat_aggregations[cat + "_MEAN"] = ['mean']
    bureau_agg = bureau.groupby('SK_ID_CURR').agg({**num_aggregations, **cat_aggregations})
    bureau_agg.columns = pd.Index(['BURO_' + e[0] + "_" + e[1].upper() for e in bureau_agg.columns.tolist()])
    active = bureau[bureau['CREDIT_ACTIVE_Active'] == 1]
    active_agg = active.groupby('SK_ID_CURR').agg(num_aggregations)
    active_agg.columns = pd.Index(['ACTIVE_' + e[0] + "_" + e[1].upper() for e in active_agg.columns.tolist()])
    bureau_agg = bureau_agg.join(active_agg, how='left', on='SK_ID_CURR')
    del active, active_agg
    gc.collect()
    closed = bureau[bureau['CREDIT_ACTIVE_Closed'] == 1]
    closed_agg = closed.groupby('SK_ID_CURR').agg(num_aggregations)
    closed_agg.columns = pd.Index(['CLOSED_' + e[0] + "_" + e[1].upper() for e in closed_agg.columns.tolist()])
    bureau_agg = bureau_agg.join(closed_agg, how='left', on='SK_ID_CURR')
    del closed, closed_agg, bureau
    gc.collect()
    return bureau_agg


def previous_applications(folder: Path) -> pd.DataFrame:
    prev = pd.read_csv(folder / 'previous_application.csv')
    prev, cat_cols = one_hot_encoder(prev, nan_as_category=True)
    prev['DAYS_FIRST_DRAWING'] = prev['DAYS_FIRST_DRAWING'].replace(365243, np.nan)
    prev['DAYS_FIRST_DUE'] = prev['DAYS_FIRST_DUE'].replace(365243, np.nan)
    prev['DAYS_LAST_DUE_1ST_VERSION'] = prev['DAYS_LAST_DUE_1ST_VERSION'].replace(365243, np.nan)
    prev['DAYS_LAST_DUE'] = prev['DAYS_LAST_DUE'].replace(365243, np.nan)
    prev['DAYS_TERMINATION'] = prev['DAYS_TERMINATION'].replace(365243, np.nan)
    prev['APP_CREDIT_PERC'] = prev['AMT_APPLICATION'] / prev['AMT_CREDIT']
    num_aggregations = {
        'AMT_ANNUITY': ['min', 'max', 'mean'],
        'AMT_APPLICATION': ['min', 'max', 'mean'],
        'AMT_CREDIT': ['min', 'max', 'mean'],
        'APP_CREDIT_PERC': ['min', 'max', 'mean', 'var'],
        'AMT_DOWN_PAYMENT': ['min', 'max', 'mean'],
        'AMT_GOODS_PRICE': ['min', 'max', 'mean'],
        'HOUR_APPR_PROCESS_START': ['min', 'max', 'mean'],
        'RATE_DOWN_PAYMENT': ['min', 'max', 'mean'],
        'DAYS_DECISION': ['min', 'max', 'mean'],
        'CNT_PAYMENT': ['mean', 'sum'],
    }
    cat_aggregations: dict[str, list[str]] = {}
    for cat in cat_cols:
        cat_aggregations[cat] = ['mean']
    prev_agg = prev.groupby('SK_ID_CURR').agg({**num_aggregations, **cat_aggregations})
    prev_agg.columns = pd.Index(['PREV_' + e[0] + "_" + e[1].upper() for e in prev_agg.columns.tolist()])
    approved = prev[prev['NAME_CONTRACT_STATUS_Approved'] == 1]
    approved_agg = approved.groupby('SK_ID_CURR').agg(num_aggregations)
    approved_agg.columns = pd.Index(['APPROVED_' + e[0] + "_" + e[1].upper() for e in approved_agg.columns.tolist()])
    prev_agg = prev_agg.join(approved_agg, how='left', on='SK_ID_CURR')
    refused = prev[prev['NAME_CONTRACT_STATUS_Refused'] == 1]
    refused_agg = refused.groupby('SK_ID_CURR').agg(num_aggregations)
    refused_agg.columns = pd.Index(['REFUSED_' + e[0] + "_" + e[1].upper() for e in refused_agg.columns.tolist()])
    prev_agg = prev_agg.join(refused_agg, how='left', on='SK_ID_CURR')
    del refused, refused_agg, approved, approved_agg, prev
    gc.collect()
    return prev_agg


def pos_cash(folder: Path) -> pd.DataFrame:
    pos = pd.read_csv(folder / 'POS_CASH_balance.csv')
    pos, cat_cols = one_hot_encoder(pos, nan_as_category=True)
    aggregations = {
        'MONTHS_BALANCE': ['max', 'mean', 'size'],
        'SK_DPD': ['max', 'mean'],
        'SK_DPD_DEF': ['max', 'mean']
    }
    for cat in cat_cols:
        aggregations[cat] = ['mean']
    pos_agg = pos.groupby('SK_ID_CURR').agg(aggregations)
    pos_agg.columns = pd.Index(['POS_' + e[0] + "_" + e[1].upper() for e in pos_agg.columns.tolist()])
    pos_agg['POS_COUNT'] = pos.groupby('SK_ID_CURR').size()
    del pos
    gc.collect()
    return pos_agg


def installments_payments(folder: Path) -> pd.DataFrame:
    ins = pd.read_csv(folder / 'installments_payments.csv')
    ins, cat_cols = one_hot_encoder(ins, nan_as_category=True)
    ins['PAYMENT_PERC'] = ins['AMT_PAYMENT'] / ins['AMT_INSTALMENT']
    ins['PAYMENT_DIFF'] = ins['AMT_INSTALMENT'] - ins['AMT_PAYMENT']
    ins['DPD'] = ins['DAYS_ENTRY_PAYMENT'] - ins['DAYS_INSTALMENT']
    ins['DBD'] = ins['DAYS_INSTALMENT'] - ins['DAYS_ENTRY_PAYMENT']
    ins['DPD'] = ins['DPD'].apply(lambda x: x if x > 0 else 0)
    ins['DBD'] = ins['DBD'].apply(lambda x: x if x > 0 else 0)
    aggregations = {
        'NUM_INSTALMENT_VERSION': ['nunique'],
        'DPD': ['max', 'mean', 'sum'],
        'DBD': ['max', 'mean', 'sum'],
        'PAYMENT_PERC': ['max', 'mean', 'sum', 'var'],
        'PAYMENT_DIFF': ['max', 'mean', 'sum', 'var'],
        'AMT_INSTALMENT': ['max', 'mean', 'sum'],
        'AMT_PAYMENT': ['min', 'max', 'mean', 'sum'],
        'DAYS_ENTRY_PAYMENT': ['max', 'mean', 'sum']
    }
    for cat in cat_cols:
        aggregations[cat] = ['mean']
    ins_agg = ins.groupby('SK_ID_CURR').agg(aggregations)
    ins_agg.columns = pd.Index(['INSTAL_' + e[0] + "_" + e[1].upper() for e in ins_agg.columns.tolist()])
    ins_agg['INSTAL_COUNT'] = ins.groupby('SK_ID_CURR').size()
    del ins
    gc.collect()
    return ins_agg


def credit_card_balance(folder: Path) -> pd.DataFrame:
    cc = pd.read_csv(folder / 'credit_card_balance.csv')
    cc, cat_cols = one_hot_encoder(cc, nan_as_category=True)
    cc.drop(['SK_ID_PREV'], axis=1, inplace=True)
    cc_agg = cc.groupby('SK_ID_CURR').agg(['min', 'max', 'mean', 'sum', 'var'])
    cc_agg.columns = pd.Index(['CC_' + e[0] + "_" + e[1].upper() for e in cc_agg.columns.tolist()])
    cc_agg['CC_COUNT'] = cc.groupby('SK_ID_CURR').size()
    del cc
    gc.collect()
    return cc_agg


# --- frame ------------------------------------------------------------------------------

def _filtered(path: Path, column: str, keep: set[str]) -> pd.DataFrame:
    chunks = pd.read_csv(path, dtype=str, keep_default_na=False, chunksize=1_000_000)
    return pd.concat([chunk[chunk[column].isin(keep)] for chunk in chunks], ignore_index=True)


def _write_client_tables(source: Path, out: Path, clients: set[str]) -> None:
    """The side tables cut to the frame's clients, text as read (original-env/build_inputs.py)."""
    bureau = _filtered(source / "bureau.csv", KEY, clients)
    bureau.to_csv(out / "bureau.csv", index=False)
    balance = _filtered(source / "bureau_balance.csv", "SK_ID_BUREAU", set(bureau["SK_ID_BUREAU"]))
    balance.to_csv(out / "bureau_balance.csv", index=False)
    for stem in CLIENT_TABLES:
        _filtered(source / f"{stem}.csv", KEY, clients).to_csv(out / f"{stem}.csv", index=False)


def _side_aggregates(folder: Path) -> list[pd.DataFrame]:
    with pd.option_context("future.infer_string", False):
        return [bureau_and_balance(folder), previous_applications(folder), pos_cash(folder),
                installments_payments(folder), credit_card_balance(folder)]


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    source = Path(kaggle.frame_cli.DATA_DIR) / COMPETITION / "data"
    cache.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=cache.parent) as tmp:
        _write_client_tables(source, Path(tmp), {str(c) for c in frame[KEY]})
        for side in _side_aggregates(Path(tmp)):
            frame = frame.join(side, how='left', on=KEY)
    frame.to_parquet(cache)
    return frame


# --- pipeline ---------------------------------------------------------------------------

class AuthorApplication(BaseEstimator, TransformerMixin):
    """Lines 45–71 over every row at once (train and test concatenated, as the author does).

    Rows with CODE_GENDER 'XNA' are dropped; the output keeps the index labels of the rest.
    """

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorApplication":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        first = list(X.columns).index(FIRST_SIDE)
        side, app = X.iloc[:, first:], X.iloc[:, :first]
        df = app.astype({c: object for c in app.columns if pd.api.types.is_string_dtype(app[c])})
        df = df[df['CODE_GENDER'] != 'XNA']
        for bin_feature in ['CODE_GENDER', 'FLAG_OWN_CAR', 'FLAG_OWN_REALTY']:
            df[bin_feature], uniques = pd.factorize(df[bin_feature])
        df, cat_cols = one_hot_encoder(df, nan_as_category=False)
        df['DAYS_EMPLOYED'] = df['DAYS_EMPLOYED'].replace(365243, np.nan)
        df['DAYS_EMPLOYED_PERC'] = df['DAYS_EMPLOYED'] / df['DAYS_BIRTH']
        df['INCOME_CREDIT_PERC'] = df['AMT_INCOME_TOTAL'] / df['AMT_CREDIT']
        df['INCOME_PER_PERSON'] = df['AMT_INCOME_TOTAL'] / df['CNT_FAM_MEMBERS']
        df['ANNUITY_INCOME_PERC'] = df['AMT_ANNUITY'] / df['AMT_INCOME_TOTAL']
        df['PAYMENT_RATE'] = df['AMT_ANNUITY'] / df['AMT_CREDIT']
        df = pd.concat([df, side.loc[df.index]], axis=1)
        return df.drop(columns=[KEY])


class KFoldLightGBM(ClassifierMixin, BaseEstimator):
    """Lines 246–289: one LGBMClassifier per KFold fold, the test score their mean."""

    def __init__(self, n_folds: int = 10, fold_seed: int = 1001, random_state: int | None = None,
                 max_depth: int = 8, num_leaves: int = 34) -> None:
        self.n_folds = n_folds
        self.fold_seed = fold_seed
        self.random_state = random_state
        self.max_depth = max_depth
        self.num_leaves = num_leaves

    def _classifier(self) -> LGBMClassifier:
        return LGBMClassifier(
            nthread=N_JOBS, n_estimators=10000, learning_rate=0.02, num_leaves=self.num_leaves,
            colsample_bytree=0.9497036, subsample=0.8715623, max_depth=self.max_depth,
            reg_alpha=0.041545473, reg_lambda=0.0735294, min_split_gain=0.0222415,
            min_child_weight=39.3259775, silent=-1, verbose=-1, random_state=self.random_state,
        )

    def fit(self, X: pd.DataFrame, y: Any) -> "KFoldLightGBM":
        y = pd.Series(np.asarray(y))
        self.classes_ = np.unique(y)
        folds = KFold(n_splits=self.n_folds, shuffle=True, random_state=self.fold_seed)
        matrix = X.to_numpy(dtype=float)
        self.models_ = []
        for train_idx, valid_idx in folds.split(matrix, y):
            train_x, train_y = matrix[train_idx], y.iloc[train_idx]
            valid_x, valid_y = matrix[valid_idx], y.iloc[valid_idx]
            clf = self._classifier()
            clf.fit(train_x, train_y, eval_set=[(train_x, train_y), (valid_x, valid_y)],
                    eval_metric='auc', callbacks=[early_stopping(200, verbose=False)])
            self.models_.append(clf)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        matrix = X.to_numpy(dtype=float)
        positive = np.zeros(len(matrix))
        for clf in self.models_:
            positive += clf.predict_proba(matrix, num_iteration=clf.best_iteration_)[:, 1] / self.n_folds
        return np.column_stack([1 - positive, positive])

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.classes_[(self.predict_proba(X)[:, 1] >= 0.5).astype(int)]


def build_pipeline() -> Pipeline:
    return Pipeline([("features", AuthorApplication()), ("model", KFoldLightGBM())])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    train, held = frame.loc[~test], frame.loc[test]
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    prepare, model = pipeline[:-1], pipeline.steps[-1][1]
    features = prepare.fit_transform(pd.concat([train, held]).drop(columns=[TARGET]))
    fit_rows = features[features.index.isin(train.index)]
    model.fit(fit_rows, frame.loc[fit_rows.index, TARGET])
    probabilities = model.predict_proba(features.loc[held.index])[:, 1]
    metric = roc_auc_score(held[TARGET], probabilities)
    labels = kaggle.labels_at_share(probabilities, float(train[TARGET].mean()))
    return RunResult(float(metric), held.index.to_numpy(), labels)
