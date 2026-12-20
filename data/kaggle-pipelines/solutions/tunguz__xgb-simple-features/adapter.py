"""CES adapter: Kaggle kernel tunguz/xgb-simple-features (E70, 01.11.2026).

home-credit-default-risk: whether a client will have payment difficulties. The
script's model re-expressed as a scikit-learn Pipeline; the script is not executed.
Line numbers are those of original/xgb-simple-features.py. The author names his base
(lines 1-3): jsaguiar's lightgbm-with-simple-features, itself a solution of the frame.

  frame    — application_train joined with the author's per-client aggregates of the
             side tables (lines 88-261: bureau_and_balance, previous_applications,
             pos_cash, installments_payments, credit_card_balance; joined in the order
             of main, lines 337-366): one-hot of text columns with a NaN column,
             bureau_balance aggregated per bureau credit and joined to bureau, the
             365243 day codes of previous_application set to NaN, APP_CREDIT_PERC,
             payment ratios and days past/before due, then the author's aggregations
             with the prefixes BURO_, ACTIVE_, CLOSED_, PREV_, APPROVED_, REFUSED_, POS_,
             INSTAL_, CC_. They are the author's data, not fitted to anything, so they
             are columns of the frame, as in the accepted shivamb adapter; MSS disturbs
             the competition's own columns (20.10/4).
  features — application_train_test (lines 33-85) over the training part and the
             holdout together, the training part first, as the author appends test to
             train: columns in sorted order (the pandas 0.23 append of two tables with
             different columns, test has no TARGET, sorts them), DAYS_EMPLOYED 365243 →
             NaN, the 18 NEW_ features (the income median by ORGANIZATION_TYPE and the
             mean that fills NEW_SCORES_STD over both parts), CODE_GENDER/FLAG_OWN_CAR/
             FLAG_OWN_REALTY as pd.factorize codes over both parts, one-hot of the other
             text columns without a NaN column, FLAG_DOCUMENT_2,4-21 dropped; then the
             side aggregates after them (the joins of main) and the ids out (feats, line
             279). The removal of CODE_GENDER == 'XNA' rows (line 40) is done in `run` on
             both parts.
  model    — kfold_xgb (lines 264-317): StratifiedKFold 10, shuffled (random_state
             1054 + model seed), and only its first fold (line 282, "Remove for full
             K-fold run"): XGBClassifier (lr 0.01, up to 10000 trees, max_depth 4,
             min_child_weight 5, subsample 0.9, colsample_bytree 0.8, binary:logistic,
             scale_pos_weight 11, seed 27 + model seed, reg_lambda 1.2) fitted on the
             other nine tenths, stopping after 200 rounds on AUC of that fold; its
             probabilities on the test rows are the submission (sub_preds, line 293).
             Model seed 0 is the author's run.

Behaviour on today's libraries (20.10/7), the same as the E71 check gives the original:
text columns are taken as object, as pandas 2018 read them; the 365243 codes are
assigned (an inplace replace on a column no longer reaches the table); the sum of the
FLAG_ columns takes numeric columns only, as pandas 0.23 did when FLAG_OWN_CAR and
FLAG_OWN_REALTY (Y/N) made the full sum fail; xgboost takes early stopping and the
metric on the estimator, and the seed as random_state. The author's eval_set also holds
the training rows; xgboost stops on the last set only, so here only the fold is
evaluated. Features go to xgboost as a float matrix in the author's column order, with
±inf (PAYMENT_PERC, APP_CREDIT_PERC and the ratios over a zero) set to ±float32 max:
xgboost 1.x+ refuses inf, the author's 2018 xgboost took it as a value beyond all others.
Not carried over: the timer, the oof/submission .npy and .csv files, the feature
importance plot (display_importances, never called), the debug switch.

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
ROC AUC, predictions are labels at the training part's class share (20.10/5).

Data: the competition's training frame as check-data built it (E65) with the side-table
aggregates (side tables read only for the clients in the frame; bureau_balance for their
bureau credits), cached as <data_dir>/frame.parquet on first load.
"""

import gc
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "tunguz/xgb-simple-features"
COMPETITION = "home-credit-default-risk"
TASK = "binary"
TARGET = "TARGET"
METRIC = "roc_auc"
MSS_COLUMNS = ("DAYS_BIRTH", "DAYS_ID_PUBLISH", "DAYS_EMPLOYED")  # 20.10/4
# The xgboost settings live inside the wrapper; mpfi moves them by name (PPS).
MODEL_PARAMS = ("max_depth", "min_child_weight")
SPLIT_SEED = kaggle.SPLIT_SEED
KEY = "SK_ID_CURR"

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))
SIDE_PREFIXES = ("BURO_", "ACTIVE_", "CLOSED_", "PREV_", "APPROVED_", "REFUSED_", "POS_",
                 "INSTAL_", "CC_")
DROP_DOCS = ['FLAG_DOCUMENT_2', 'FLAG_DOCUMENT_4', 'FLAG_DOCUMENT_5', 'FLAG_DOCUMENT_6',
             'FLAG_DOCUMENT_7', 'FLAG_DOCUMENT_8', 'FLAG_DOCUMENT_9', 'FLAG_DOCUMENT_10',
             'FLAG_DOCUMENT_11', 'FLAG_DOCUMENT_12', 'FLAG_DOCUMENT_13', 'FLAG_DOCUMENT_14',
             'FLAG_DOCUMENT_15', 'FLAG_DOCUMENT_16', 'FLAG_DOCUMENT_17', 'FLAG_DOCUMENT_18',
             'FLAG_DOCUMENT_19', 'FLAG_DOCUMENT_20', 'FLAG_DOCUMENT_21']
NOT_FEATURES = ['TARGET', 'SK_ID_CURR', 'SK_ID_BUREAU', 'SK_ID_PREV', 'index']
# xgboost 1.x+ refuses inf, which the author's 2018 xgboost took as a value beyond all others.
BIG = float(np.finfo(np.float32).max)


def _is_text(column: pd.Series) -> bool:
    return column.dtype == object or pd.api.types.is_string_dtype(column)


def one_hot_encoder(df: pd.DataFrame, nan_as_category: bool = True) -> tuple[pd.DataFrame, list[str]]:
    original_columns = list(df.columns)
    categorical_columns = [col for col in df.columns if _is_text(df[col])]
    df = pd.get_dummies(df, columns=categorical_columns, dummy_na=nan_as_category)
    new_columns = [c for c in df.columns if c not in original_columns]
    return df, new_columns


def bureau_and_balance(bureau: pd.DataFrame, bb: pd.DataFrame, nan_as_category: bool = True) -> pd.DataFrame:
    bb, bb_cat = one_hot_encoder(bb, nan_as_category)
    bureau, bureau_cat = one_hot_encoder(bureau, nan_as_category)
    bb_aggregations: dict[str, list[str]] = {'MONTHS_BALANCE': ['min', 'max', 'size']}
    for col in bb_cat:
        bb_aggregations[col] = ['mean']
    bb_agg = bb.groupby('SK_ID_BUREAU').agg(bb_aggregations)
    bb_agg.columns = pd.Index([e[0] + "_" + e[1].upper() for e in bb_agg.columns.tolist()])
    bureau = bureau.join(bb_agg, how='left', on='SK_ID_BUREAU')
    bureau.drop(['SK_ID_BUREAU'], axis=1, inplace=True)
    num_aggregations = {
        'DAYS_CREDIT': ['mean', 'var'],
        'DAYS_CREDIT_ENDDATE': ['mean'],
        'DAYS_CREDIT_UPDATE': ['mean'],
        'CREDIT_DAY_OVERDUE': ['mean'],
        'AMT_CREDIT_MAX_OVERDUE': ['mean'],
        'AMT_CREDIT_SUM': ['mean', 'sum'],
        'AMT_CREDIT_SUM_DEBT': ['mean', 'sum'],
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
    closed = bureau[bureau['CREDIT_ACTIVE_Closed'] == 1]
    closed_agg = closed.groupby('SK_ID_CURR').agg(num_aggregations)
    closed_agg.columns = pd.Index(['CLOSED_' + e[0] + "_" + e[1].upper() for e in closed_agg.columns.tolist()])
    return bureau_agg.join(closed_agg, how='left', on='SK_ID_CURR')


def previous_applications(prev: pd.DataFrame) -> pd.DataFrame:
    prev, cat_cols = one_hot_encoder(prev, nan_as_category=True)
    for column in ['DAYS_FIRST_DRAWING', 'DAYS_FIRST_DUE', 'DAYS_LAST_DUE_1ST_VERSION',
                   'DAYS_LAST_DUE', 'DAYS_TERMINATION']:
        prev[column] = prev[column].replace(365243, np.nan)
    prev['APP_CREDIT_PERC'] = prev['AMT_APPLICATION'] / prev['AMT_CREDIT']
    num_aggregations = {
        'AMT_ANNUITY': ['max', 'mean'],
        'AMT_APPLICATION': ['max', 'mean'],
        'AMT_CREDIT': ['max', 'mean'],
        'APP_CREDIT_PERC': ['max', 'mean'],
        'AMT_DOWN_PAYMENT': ['max', 'mean'],
        'AMT_GOODS_PRICE': ['max', 'mean'],
        'HOUR_APPR_PROCESS_START': ['max', 'mean'],
        'RATE_DOWN_PAYMENT': ['max', 'mean'],
        'DAYS_DECISION': ['max', 'mean'],
        'CNT_PAYMENT': ['mean', 'sum'],
    }
    cat_aggregations = {cat: ['mean'] for cat in cat_cols}
    prev_agg = prev.groupby('SK_ID_CURR').agg({**num_aggregations, **cat_aggregations})
    prev_agg.columns = pd.Index(['PREV_' + e[0] + "_" + e[1].upper() for e in prev_agg.columns.tolist()])
    approved = prev[prev['NAME_CONTRACT_STATUS_Approved'] == 1]
    approved_agg = approved.groupby('SK_ID_CURR').agg(num_aggregations)
    approved_agg.columns = pd.Index(['APPROVED_' + e[0] + "_" + e[1].upper() for e in approved_agg.columns.tolist()])
    prev_agg = prev_agg.join(approved_agg, how='left', on='SK_ID_CURR')
    refused = prev[prev['NAME_CONTRACT_STATUS_Refused'] == 1]
    refused_agg = refused.groupby('SK_ID_CURR').agg(num_aggregations)
    refused_agg.columns = pd.Index(['REFUSED_' + e[0] + "_" + e[1].upper() for e in refused_agg.columns.tolist()])
    return prev_agg.join(refused_agg, how='left', on='SK_ID_CURR')


def pos_cash(pos: pd.DataFrame) -> pd.DataFrame:
    pos, cat_cols = one_hot_encoder(pos, nan_as_category=True)
    aggregations: dict[str, list[str]] = {
        'MONTHS_BALANCE': ['max', 'mean', 'size'],
        'SK_DPD': ['max', 'mean'],
        'SK_DPD_DEF': ['max', 'mean']
    }
    for cat in cat_cols:
        aggregations[cat] = ['mean']
    pos_agg = pos.groupby('SK_ID_CURR').agg(aggregations)
    pos_agg.columns = pd.Index(['POS_' + e[0] + "_" + e[1].upper() for e in pos_agg.columns.tolist()])
    pos_agg['POS_COUNT'] = pos.groupby('SK_ID_CURR').size()
    return pos_agg


def installments_payments(ins: pd.DataFrame) -> pd.DataFrame:
    ins, cat_cols = one_hot_encoder(ins, nan_as_category=True)
    ins['PAYMENT_PERC'] = ins['AMT_PAYMENT'] / ins['AMT_INSTALMENT']
    ins['PAYMENT_DIFF'] = ins['AMT_INSTALMENT'] - ins['AMT_PAYMENT']
    ins['DPD'] = ins['DAYS_ENTRY_PAYMENT'] - ins['DAYS_INSTALMENT']
    ins['DBD'] = ins['DAYS_INSTALMENT'] - ins['DAYS_ENTRY_PAYMENT']
    ins['DPD'] = ins['DPD'].apply(lambda x: x if x > 0 else 0)
    ins['DBD'] = ins['DBD'].apply(lambda x: x if x > 0 else 0)
    aggregations: dict[str, list[str]] = {
        'NUM_INSTALMENT_VERSION': ['nunique'],
        'DPD': ['max', 'mean', 'sum', 'min', 'std'],
        'DBD': ['max', 'mean', 'sum', 'min', 'std'],
        'PAYMENT_PERC': ['max', 'mean', 'var', 'min', 'std'],
        'PAYMENT_DIFF': ['max', 'mean', 'var', 'min', 'std'],
        'AMT_INSTALMENT': ['max', 'mean', 'sum', 'min', 'std'],
        'AMT_PAYMENT': ['min', 'max', 'mean', 'sum', 'std'],
        'DAYS_ENTRY_PAYMENT': ['max', 'mean', 'sum', 'std']
    }
    for cat in cat_cols:
        aggregations[cat] = ['mean']
    ins_agg = ins.groupby('SK_ID_CURR').agg(aggregations)
    ins_agg.columns = pd.Index(['INSTAL_' + e[0] + "_" + e[1].upper() for e in ins_agg.columns.tolist()])
    ins_agg['INSTAL_COUNT'] = ins.groupby('SK_ID_CURR').size()
    return ins_agg


def credit_card_balance(cc: pd.DataFrame) -> pd.DataFrame:
    cc, cat_cols = one_hot_encoder(cc, nan_as_category=True)
    cc.drop(['SK_ID_PREV'], axis=1, inplace=True)
    cc_agg = cc.groupby('SK_ID_CURR').agg(['max', 'mean', 'sum', 'var'])
    cc_agg.columns = pd.Index(['CC_' + e[0] + "_" + e[1].upper() for e in cc_agg.columns.tolist()])
    cc_agg['CC_COUNT'] = cc.groupby('SK_ID_CURR').size()
    return cc_agg


def read_for(path: Path, key: str, ids: set[int]) -> pd.DataFrame:
    parts = [
        chunk[chunk[key].isin(ids)]
        for chunk in pd.read_csv(path, chunksize=1_000_000, low_memory=False)
    ]
    return pd.concat(parts, ignore_index=True)


def side_tables(folder: Path, clients: set[int]) -> dict[str, pd.DataFrame]:
    """The side tables restricted to the frame's clients, as the E71 original reads them too."""
    tables = {stem: read_for(folder / f"{stem}.csv", KEY, clients)
              for stem in ("bureau", "previous_application", "POS_CASH_balance",
                           "installments_payments", "credit_card_balance")}
    tables["bureau_balance"] = read_for(folder / "bureau_balance.csv", "SK_ID_BUREAU",
                                        set(tables["bureau"]["SK_ID_BUREAU"]))
    return tables


def _side_aggregates(folder: Path, clients: set[int]) -> pd.DataFrame:
    tables = side_tables(folder, clients)
    parts = [
        bureau_and_balance(tables.pop("bureau"), tables.pop("bureau_balance")),
        previous_applications(tables.pop("previous_application")),
        pos_cash(tables.pop("POS_CASH_balance")),
        installments_payments(tables.pop("installments_payments")),
        credit_card_balance(tables.pop("credit_card_balance")),
    ]
    out = pd.DataFrame(index=pd.Index(sorted(clients), name=KEY))
    for part in parts:
        out = out.join(part, how='left')
        gc.collect()
    return out


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    folder = Path(kaggle.frame_cli.DATA_DIR) / COMPETITION / "data"
    side = _side_aggregates(folder, set(frame[KEY]))
    frame = frame.merge(side, left_on=KEY, right_index=True, how="left")
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def application_features(df: pd.DataFrame) -> pd.DataFrame:
    """application_train_test (lines 33-85) after the append, reset_index and the XNA filter."""
    df = df[sorted(df.columns)].reset_index()
    df = df.astype({c: object for c in df.columns if _is_text(df[c])})
    docs = [_f for _f in df.columns if 'FLAG_DOC' in _f]
    live = [_f for _f in df.columns if ('FLAG_' in _f) & ('FLAG_DOC' not in _f) & ('_FLAG_' not in _f)]
    df['DAYS_EMPLOYED'] = df['DAYS_EMPLOYED'].replace(365243, np.nan)
    inc_by_org = df[['AMT_INCOME_TOTAL', 'ORGANIZATION_TYPE']].groupby('ORGANIZATION_TYPE').median()['AMT_INCOME_TOTAL']
    df['NEW_CREDIT_TO_ANNUITY_RATIO'] = df['AMT_CREDIT'] / df['AMT_ANNUITY']
    df['NEW_CREDIT_TO_GOODS_RATIO'] = df['AMT_CREDIT'] / df['AMT_GOODS_PRICE']
    df['NEW_DOC_IND_KURT'] = df[docs].kurtosis(axis=1)
    # live holds FLAG_OWN_CAR/FLAG_OWN_REALTY (Y/N); pandas 0.23 dropped them from the sum.
    df['NEW_LIVE_IND_SUM'] = df[live].sum(axis=1, numeric_only=True)
    df['NEW_INC_PER_CHLD'] = df['AMT_INCOME_TOTAL'] / (1 + df['CNT_CHILDREN'])
    df['NEW_INC_BY_ORG'] = df['ORGANIZATION_TYPE'].map(inc_by_org)
    df['NEW_EMPLOY_TO_BIRTH_RATIO'] = df['DAYS_EMPLOYED'] / df['DAYS_BIRTH']
    df['NEW_ANNUITY_TO_INCOME_RATIO'] = df['AMT_ANNUITY'] / (1 + df['AMT_INCOME_TOTAL'])
    df['NEW_SOURCES_PROD'] = df['EXT_SOURCE_1'] * df['EXT_SOURCE_2'] * df['EXT_SOURCE_3']
    df['NEW_EXT_SOURCES_MEAN'] = df[['EXT_SOURCE_1', 'EXT_SOURCE_2', 'EXT_SOURCE_3']].mean(axis=1)
    df['NEW_SCORES_STD'] = df[['EXT_SOURCE_1', 'EXT_SOURCE_2', 'EXT_SOURCE_3']].std(axis=1)
    df['NEW_SCORES_STD'] = df['NEW_SCORES_STD'].fillna(df['NEW_SCORES_STD'].mean())
    df['NEW_CAR_TO_BIRTH_RATIO'] = df['OWN_CAR_AGE'] / df['DAYS_BIRTH']
    df['NEW_CAR_TO_EMPLOY_RATIO'] = df['OWN_CAR_AGE'] / df['DAYS_EMPLOYED']
    df['NEW_PHONE_TO_BIRTH_RATIO'] = df['DAYS_LAST_PHONE_CHANGE'] / df['DAYS_BIRTH']
    df['NEW_PHONE_TO_BIRTH_RATIO_EMPLOYER'] = df['DAYS_LAST_PHONE_CHANGE'] / df['DAYS_EMPLOYED']
    df['NEW_CREDIT_TO_INCOME_RATIO'] = df['AMT_CREDIT'] / df['AMT_INCOME_TOTAL']
    for bin_feature in ['CODE_GENDER', 'FLAG_OWN_CAR', 'FLAG_OWN_REALTY']:
        df[bin_feature], _ = pd.factorize(df[bin_feature])
    df, _ = one_hot_encoder(df, nan_as_category=False)
    return df.drop(DROP_DOCS, axis=1)


class AuthorFeatures(BaseEstimator, TransformerMixin):
    """application_train_test and the joins of main over every row at once, as the author's append."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorFeatures":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        side = [c for c in X.columns if c.startswith(SIDE_PREFIXES)]
        application = application_features(X.drop(columns=side + [TARGET], errors="ignore"))
        df = pd.concat([application, X[side].reset_index(drop=True)], axis=1)
        return df[[f for f in df.columns if f not in NOT_FEATURES]]


def _finite(X: pd.DataFrame) -> np.ndarray:
    matrix = np.asarray(X, dtype=float)
    matrix[np.isposinf(matrix)] = BIG
    matrix[np.isneginf(matrix)] = -BIG
    return matrix


class FirstFoldXGB(ClassifierMixin, BaseEstimator):
    """kfold_xgb (lines 264-317): the first fold of a stratified 10-fold split, early-stopped on it."""

    def __init__(self, num_folds: int = 10, random_state: int = 0, max_depth: int = 4,
                 min_child_weight: float = 5) -> None:
        self.num_folds = num_folds
        self.random_state = random_state
        self.max_depth = max_depth
        self.min_child_weight = min_child_weight

    def fit(self, X: pd.DataFrame, y: Any) -> "FirstFoldXGB":
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        matrix = _finite(X)
        folds = StratifiedKFold(n_splits=self.num_folds, shuffle=True, random_state=1054 + self.random_state)
        train_idx, valid_idx = next(folds.split(matrix, y))
        self.model_ = xgb.XGBClassifier(
            learning_rate=0.01, n_estimators=10000, max_depth=self.max_depth,
            min_child_weight=self.min_child_weight, subsample=0.9, colsample_bytree=0.8,
            objective='binary:logistic', n_jobs=N_JOBS, scale_pos_weight=11,
            random_state=27 + self.random_state, reg_lambda=1.2, eval_metric='auc',
            early_stopping_rounds=200,
        )
        self.model_.fit(matrix[train_idx], y[train_idx],
                        eval_set=[(matrix[valid_idx], y[valid_idx])], verbose=False)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return self.model_.predict_proba(_finite(X))

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.classes_[(self.predict_proba(X)[:, 1] >= 0.5).astype(int)]


def build_pipeline() -> Pipeline:
    return Pipeline([("features", AuthorFeatures()), ("model", FirstFoldXGB())])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    train, held = frame.loc[~test], frame.loc[test]
    train = train[train['CODE_GENDER'] != 'XNA']
    held = held[held['CODE_GENDER'] != 'XNA']
    prepare, model = pipeline[:-1], pipeline.steps[-1][1]
    features = prepare.fit_transform(pd.concat([train, held]).drop(columns=[TARGET]))
    model.fit(features.iloc[:len(train)], train[TARGET].to_numpy(dtype=float))
    probabilities = model.predict_proba(features.iloc[len(train):])[:, 1]
    metric = roc_auc_score(held[TARGET], probabilities)
    labels = kaggle.labels_at_share(probabilities, float(frame.loc[~test, TARGET].mean()))
    return RunResult(float(metric), held.index.to_numpy(), labels)
