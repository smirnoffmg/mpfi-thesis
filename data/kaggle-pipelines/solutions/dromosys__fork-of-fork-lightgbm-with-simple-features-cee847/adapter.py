"""CES adapter: Kaggle kernel dromosys/fork-of-fork-lightgbm-with-simple-features-cee847 (E70, 05.11.2026).

home-credit-default-risk: whether a client will have payment difficulties. The script's
model re-expressed as a scikit-learn Pipeline; the script is not executed. Line numbers
are those of original/fork-of-fork-lightgbm-with-simple-features-cee847.py.

  frame    — the competition's application table (E65 frame) joined, in the author's order,
             with the author's per-client aggregates of the side tables: bureau with
             bureau_balance (lines 82–137, "BURO_", "ACTIVE_", "CLOSED_"),
             previous_application (140–183, "PREV_", "APPROVED_", "REFUSED_"),
             POS_CASH_balance (186–204, "POS_"), installments_payments (207–237, "INSTAL_")
             and credit_card_balance (240–251, "CC_"); the joins are lines 333–362. Each
             aggregate is the author's code over the side-table rows of one client, nothing
             fitted across clients, so they are columns of the frame as in the accepted
             shivamb adapter; MSS disturbs the application's own columns (20.10/4). The side
             tables are read only for the clients of the frame (bureau_balance: their bureau
             credits), so a one-hot column of a category none of them has does not exist.
             The aggregates are stored as float64: the model sees every column as a float
             (below), and a boolean MAX column with a missing client is no longer a type.
  features — application_train_test (lines 29–79) over the training part and the holdout
             together, as the author runs it over train and test: rows with CODE_GENDER XNA
             dropped (line 36), DAYS_EMPLOYED 365243 → NaN (42), the NEW_ ratios, document
             kurtosis and flag sum (46–62), with the median income by ORGANIZATION_TYPE
             (44) and the fill of NEW_SCORES_STD by its mean (57) computed over both parts,
             pd.factorize of CODE_GENDER, FLAG_OWN_CAR, FLAG_OWN_REALTY in the order of the
             rows (65–66), one-hot of the other text columns over both parts (68) and the
             19 FLAG_DOCUMENT columns of lines 69–76 dropped; then the frame's aggregates.
  model    — kfold_lightgbm (lines 255–317): KFold(5, shuffle, random_state 47) over the
             training rows; in each fold LGBMClassifier (n_estimators 10000, lr 0.02, 32
             leaves, max_depth 8, colsample_bytree 0.9497036, subsample 0.8715623,
             reg_alpha 0.04, reg_lambda 0.073, min_split_gain 0.0222415, min_child_weight 40,
             silent -1, verbose -1, nthread) fitted with eval_set [fold train, fold valid],
             AUC, early stopping after 200 rounds; the holdout score is the mean of the five
             folds' predict_proba at best_iteration_ (line 300). The out-of-fold AUC the
             author prints (line 311) is kept as `oof_auc_`.

Seeds: the fold seed 47 is the author's and stays; the author leaves LightGBM's own default
seeds (only feature_fraction_seed acts: subsample without subsample_freq draws no bags), here
replaced by the run seed (random_state).

Behaviour on today's libraries (20.10/7), the same as the E71 check gives the original:
text columns of pandas 3 (str dtype) are one-hot encoded as the author's object columns
were; DAYS_EMPLOYED and the five DAYS_ columns of previous_application are replaced by
assignment (pandas 3 Copy-on-Write makes the author's chained inplace replace a no-op); the
flag sum takes numeric columns only, as the author's pandas did by dropping FLAG_OWN_CAR and
FLAG_OWN_REALTY ('Y'/'N'); LightGBM 4 gets early stopping and logging as callbacks and a
float matrix without names (it refuses object columns).

Not carried over: the feature-importance table and plot (lines 302–306, 316, 320–327), the
timer prints, the submission file.

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric ROC AUC,
predictions are labels at the training part's class share (20.10/5).

Data: the competition's training frame as check-data built it (E65) with the side-table
aggregates, cached as <data_dir>/frame.parquet on first load.
"""

import gc
import io
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, early_stopping, log_evaluation
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "dromosys/fork-of-fork-lightgbm-with-simple-features-cee847"
COMPETITION = "home-credit-default-risk"
TASK = "binary"
TARGET = "TARGET"
METRIC = "roc_auc"
MSS_COLUMNS = ("DAYS_BIRTH", "DAYS_ID_PUBLISH", "DAYS_EMPLOYED")  # 20.10/4
# The LightGBM settings live inside the fold wrapper; mpfi moves them by name (PPS).
MODEL_PARAMS = ("max_depth", "num_leaves")
SPLIT_SEED = kaggle.SPLIT_SEED
KEY = "SK_ID_CURR"
SIDE_PREFIXES = ("BURO_", "ACTIVE_", "CLOSED_", "PREV_", "APPROVED_", "REFUSED_", "POS_",
                 "INSTAL_", "CC_")
NOT_FEATURES = ["TARGET", "SK_ID_CURR", "SK_ID_BUREAU", "SK_ID_PREV", "index"]
DROP_DOCS = ['FLAG_DOCUMENT_2', 'FLAG_DOCUMENT_4',
             'FLAG_DOCUMENT_5', 'FLAG_DOCUMENT_6', 'FLAG_DOCUMENT_7',
             'FLAG_DOCUMENT_8', 'FLAG_DOCUMENT_9', 'FLAG_DOCUMENT_10',
             'FLAG_DOCUMENT_11', 'FLAG_DOCUMENT_12', 'FLAG_DOCUMENT_13',
             'FLAG_DOCUMENT_14', 'FLAG_DOCUMENT_15', 'FLAG_DOCUMENT_16',
             'FLAG_DOCUMENT_17', 'FLAG_DOCUMENT_18', 'FLAG_DOCUMENT_19',
             'FLAG_DOCUMENT_20', 'FLAG_DOCUMENT_21']

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))


def one_hot_encoder(df: pd.DataFrame, nan_as_category: bool = True) -> tuple[pd.DataFrame, list[str]]:
    original_columns = list(df.columns)
    categorical_columns = [col for col in df.columns
                           if df[col].dtype == 'object' or pd.api.types.is_string_dtype(df[col])]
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
    cat_aggregations = {}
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
    bureau_agg = bureau_agg.join(closed_agg, how='left', on='SK_ID_CURR')
    return bureau_agg


def previous_applications(prev: pd.DataFrame) -> pd.DataFrame:
    prev, cat_cols = one_hot_encoder(prev, nan_as_category=True)
    for column in ('DAYS_FIRST_DRAWING', 'DAYS_FIRST_DUE', 'DAYS_LAST_DUE_1ST_VERSION',
                   'DAYS_LAST_DUE', 'DAYS_TERMINATION'):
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
    cat_aggregations = {}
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
    return prev_agg


def pos_cash(pos: pd.DataFrame) -> pd.DataFrame:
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
    return pos_agg


def installments_payments(ins: pd.DataFrame) -> pd.DataFrame:
    ins, cat_cols = one_hot_encoder(ins, nan_as_category=True)
    ins['PAYMENT_PERC'] = ins['AMT_PAYMENT'] / ins['AMT_INSTALMENT']
    ins['PAYMENT_DIFF'] = ins['AMT_INSTALMENT'] - ins['AMT_PAYMENT']
    ins['DPD'] = ins['DAYS_ENTRY_PAYMENT'] - ins['DAYS_INSTALMENT']
    ins['DBD'] = ins['DAYS_INSTALMENT'] - ins['DAYS_ENTRY_PAYMENT']
    ins['DPD'] = ins['DPD'].apply(lambda x: x if x > 0 else 0)
    ins['DBD'] = ins['DBD'].apply(lambda x: x if x > 0 else 0)
    aggregations = {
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


def _read_rows(path: Path, column: str, keep: set[int]) -> pd.DataFrame:
    """The rows of the given keys, parsed from their own lines as the E71 input files are."""
    keys = pd.concat(
        chunk[column] for chunk in pd.read_csv(path, usecols=[column], chunksize=2_000_000)
    ).to_numpy()
    mask = np.isin(keys, list(keep))
    buffer = io.StringIO()
    with path.open() as fin:
        buffer.write(fin.readline())
        for i, line in enumerate(fin):
            if mask[i]:
                buffer.write(line)
    buffer.seek(0)
    return pd.read_csv(buffer)


def _side_aggregates(folder: Path, clients: set[int]) -> list[pd.DataFrame]:
    bureau = _read_rows(folder / "bureau.csv", KEY, clients)
    bb = _read_rows(folder / "bureau_balance.csv", "SK_ID_BUREAU", set(bureau["SK_ID_BUREAU"]))
    out = [bureau_and_balance(bureau, bb)]
    del bureau, bb
    gc.collect()
    for stem, build in (("previous_application", previous_applications), ("POS_CASH_balance", pos_cash),
                        ("installments_payments", installments_payments),
                        ("credit_card_balance", credit_card_balance)):
        out.append(build(_read_rows(folder / f"{stem}.csv", KEY, clients)))
        gc.collect()
    return out


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    folder = Path(kaggle.frame_cli.DATA_DIR) / COMPETITION / "data"
    application = list(frame.columns)
    for aggregate in _side_aggregates(folder, set(frame[KEY])):
        frame = frame.join(aggregate, how='left', on=KEY)
    side = [c for c in frame.columns if c not in application]
    frame = pd.concat([frame[application], frame[side].astype(float)], axis=1)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


class AuthorFeatures(BaseEstimator, TransformerMixin):
    """application_train_test (lines 29–79) over every row given, then the side aggregates."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorFeatures":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        side = [c for c in X.columns if c.startswith(SIDE_PREFIXES)]
        df = X.drop(columns=side + [TARGET], errors="ignore")
        df = df[df['CODE_GENDER'] != 'XNA']
        docs = [_f for _f in df.columns if 'FLAG_DOC' in _f]
        live = [_f for _f in df.columns if ('FLAG_' in _f) & ('FLAG_DOC' not in _f) & ('_FLAG_' not in _f)]
        df['DAYS_EMPLOYED'] = df['DAYS_EMPLOYED'].replace(365243, np.nan)
        inc_by_org = df[['AMT_INCOME_TOTAL', 'ORGANIZATION_TYPE']].groupby('ORGANIZATION_TYPE').median()['AMT_INCOME_TOTAL']
        df['NEW_CREDIT_TO_ANNUITY_RATIO'] = df['AMT_CREDIT'] / df['AMT_ANNUITY']
        df['NEW_CREDIT_TO_GOODS_RATIO'] = df['AMT_CREDIT'] / df['AMT_GOODS_PRICE']
        df['NEW_DOC_IND_KURT'] = df[docs].kurtosis(axis=1)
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
            df[bin_feature], uniques = pd.factorize(df[bin_feature])
        df, cat_cols = one_hot_encoder(df, nan_as_category=False)
        df = df.drop(DROP_DOCS, axis=1)
        df = pd.concat([df, X.loc[df.index, side]], axis=1)
        return df[[f for f in df.columns if f not in NOT_FEATURES]]


class KFoldLightGBM(ClassifierMixin, BaseEstimator):
    """kfold_lightgbm (lines 255–317): five LightGBM folds, the holdout score their mean."""

    def __init__(self, num_folds: int = 5, fold_seed: int = 47, random_state: int | None = None,
                 max_depth: int = 8, num_leaves: int = 32) -> None:
        self.num_folds = num_folds
        self.fold_seed = fold_seed
        self.random_state = random_state
        self.max_depth = max_depth
        self.num_leaves = num_leaves

    def _model(self) -> LGBMClassifier:
        return LGBMClassifier(
            nthread=N_JOBS,
            n_estimators=10000,
            learning_rate=0.02,
            num_leaves=self.num_leaves,
            colsample_bytree=0.9497036,
            subsample=0.8715623,
            max_depth=self.max_depth,
            reg_alpha=0.04,
            reg_lambda=0.073,
            min_split_gain=0.0222415,
            min_child_weight=40,
            silent=-1,
            verbose=-1,
            random_state=self.random_state,
        )

    def fit(self, X: pd.DataFrame, y: Any) -> "KFoldLightGBM":
        y = pd.Series(np.asarray(y))
        self.classes_ = np.unique(y)
        folds = KFold(n_splits=self.num_folds, shuffle=True, random_state=self.fold_seed)
        oof_preds = np.zeros(X.shape[0])
        self.models_ = []
        for train_idx, valid_idx in folds.split(X, y):
            train_x, train_y = X.iloc[train_idx], y.iloc[train_idx]
            valid_x, valid_y = X.iloc[valid_idx], y.iloc[valid_idx]
            train_x, valid_x = train_x.to_numpy(dtype=float), valid_x.to_numpy(dtype=float)
            clf = self._model()
            clf.fit(train_x, train_y, eval_set=[(train_x, train_y), (valid_x, valid_y)],
                    eval_metric='auc', callbacks=[early_stopping(200, verbose=False), log_evaluation(0)])
            oof_preds[valid_idx] = clf.predict_proba(valid_x, num_iteration=clf.best_iteration_)[:, 1]
            self.models_.append(clf)
        self.oof_auc_ = float(roc_auc_score(y, oof_preds))
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        matrix = X.to_numpy(dtype=float)
        positive = np.zeros(X.shape[0])
        for clf in self.models_:
            positive += clf.predict_proba(matrix, num_iteration=clf.best_iteration_)[:, 1] / self.num_folds
        return np.column_stack([1 - positive, positive])

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.classes_[(self.predict_proba(X)[:, 1] >= 0.5).astype(int)]


def build_pipeline() -> Pipeline:
    return Pipeline([("features", AuthorFeatures()), ("model", KFoldLightGBM())])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    train, held = frame.loc[~test], frame.loc[test]
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    prepare, model = pipeline[:-1], pipeline.steps[-1][1]
    # Train and holdout pass the author's feature code together (lines 31–34); XNA rows go.
    features = prepare.fit_transform(pd.concat([train, held]).drop(columns=[TARGET]))
    fit_rows = features.loc[features.index.isin(train.index)]
    held_rows = features.loc[features.index.isin(held.index)]
    model.fit(fit_rows, train.loc[fit_rows.index, TARGET])
    probabilities = model.predict_proba(held_rows)[:, 1]
    metric = roc_auc_score(held.loc[held_rows.index, TARGET], probabilities)
    labels = kaggle.labels_at_share(probabilities, float(train[TARGET].mean()))
    return RunResult(float(metric), held_rows.index.to_numpy(), labels)
