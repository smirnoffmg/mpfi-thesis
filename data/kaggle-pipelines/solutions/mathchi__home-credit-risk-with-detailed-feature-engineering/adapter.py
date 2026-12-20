"""CES adapter: Kaggle kernel mathchi/home-credit-risk-with-detailed-feature-engineering (E70, 06.11.2026).

home-credit-default-risk: whether a client will have payment difficulties. The
notebook's model re-expressed as a scikit-learn Pipeline; the notebook is not executed.
Cell numbers are those of the .ipynb.

  frame       — application_train joined, as the author joins them (cell 24), with the
                per-client aggregates of the side tables, computed by the author's code on
                the whole Kaggle side tables (every client, as the author reads them):
                bureau + bureau_balance ("BB_", cell 11), installments_payments and
                POS_CASH_balance per previous loan merged into previous_application and
                aggregated per client ("PREV_", cells 13, 16, 21, 24), credit_card_balance
                ("CCB_", cell 18). They are the author's data, not fitted to anything, so
                they are columns of the frame, as in the accepted shivamb adapter of this
                competition; MSS disturbs the application's own columns (20.10/4).
  application — cell 9 over the training part and the holdout together, as the author
                does train and test: rows with CODE_GENDER 'XNA' dropped, CODE_GENDER,
                FLAG_OWN_CAR, FLAG_OWN_REALTY label encoded, every text column one-hot with
                a NaN column (pd.get_dummies, dummy_na), DAYS_EMPLOYED 365243 set to NaN,
                five ratios (NEW_DAYS_EMPLOYED_PERC, NEW_INCOME_CREDIT_PERC,
                NEW_INCOME_PER_PERSON, NEW_ANNUITY_INCOME_PERC, NEW_PAYMENT_RATE), prefix
                "APP_"; then the side columns after it (cell 24) and every character that
                is not alphanumeric replaced by "_" (cell 31).
  model       — cell 31: KFold(10, shuffle, random_state 1001) over the training rows; in
                each fold an LGBMClassifier (10000 trees, lr 0.02, 34 leaves, colsample_bytree
                0.9497036, subsample 0.8715623, max_depth 8, reg_alpha 0.041545473,
                reg_lambda 0.0735294, min_split_gain 0.0222415, min_child_weight 39.3259775)
                stopping after 200 rounds on AUC and log loss of the held-out fold; the
                holdout score is the sum of the ten folds' probabilities at their best
                iteration, each divided by 10. The author sets no seed; run seed s adds s
                to each of LightGBM's default seeds (data_random_seed 1,
                feature_fraction_seed 2, bagging_seed 3, drop_seed 4, objective_seed 5,
                extra_seed 6), so seed 0 is the author's run; KFold keeps his 1001.

Behaviour on today's libraries (20.10/7), the same as the E71 check gives the original
(original-env/patches.md names the error each one follows): DataFrame.append → pd.concat;
the chained DAYS_EMPLOYED replace(..., inplace=True), a no-op under pandas 3
Copy-on-Write, is an assignment; the previous_application text columns are found by
dtype object or pandas 3 str; the credit_card_balance dummies are uint8, as pandas 1.x made
them (bool dummies give object min/max columns that LightGBM refuses); early stopping is
a LightGBM 4 callback.

The author fits the encoders on train and test together; here on the training part and
the holdout together (own-stat, e70.note). Not carried over: the ASCII heart (cell 7),
the commented-out grid search (cells 27–28), the out-of-fold AUC prints and the feature
importance frame and plot (cells 6, 31), which feed nothing into the submission; the
submission file.

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
ROC AUC, predictions are labels at the training part's class share (20.10/5).

Data: the competition's training frame as check-data built it (E65) with the side-table
aggregates, cached as <data_dir>/frame.parquet on first load. The side tables are those
of kaggle_data/home-credit-default-risk/data (Kaggle download of 12.10.2026).
"""

import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, early_stopping
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "mathchi/home-credit-risk-with-detailed-feature-engineering"
COMPETITION = "home-credit-default-risk"
TASK = "binary"
TARGET = "TARGET"
METRIC = "roc_auc"
MSS_COLUMNS = ("DAYS_BIRTH", "DAYS_ID_PUBLISH", "DAYS_EMPLOYED")  # 20.10/4
MODEL_PARAMS = ("model__num_leaves", "model__max_depth")
SPLIT_SEED = kaggle.SPLIT_SEED
KEY = "SK_ID_CURR"
SIDE_PREFIXES = ("PREV_", "CCB_", "BB_")

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))


def _text_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if df[c].dtypes == "O" or pd.api.types.is_string_dtype(df[c])]


# --- side tables, the author's cells 11-24 -------------------------------------------------

def bureau_bb(folder: Path) -> pd.DataFrame:
    bb = pd.read_csv(folder / 'bureau_balance.csv')
    bb = pd.get_dummies(bb, dummy_na=True)
    agg_list = {"MONTHS_BALANCE": "count",
                "STATUS_0": ["sum", "mean"],
                "STATUS_1": ["sum"],
                "STATUS_2": ["sum"],
                "STATUS_3": ["sum"],
                "STATUS_4": ["sum"],
                "STATUS_5": ["sum"],
                "STATUS_C": ["sum", "mean"],
                "STATUS_X": ["sum", "mean"]}
    bb_agg = bb.groupby("SK_ID_BUREAU").agg(agg_list)
    bb_agg.columns = pd.Index([col[0] + "_" + col[1].upper() for col in bb_agg.columns.tolist()])
    # ^ is the author's: XOR, not a power.
    bb_agg['NEW_STATUS_SCORE'] = (bb_agg['STATUS_1_SUM'] + bb_agg['STATUS_2_SUM'] ^ 2 + bb_agg['STATUS_3_SUM'] ^ 3
                                  + bb_agg['STATUS_4_SUM'] ^ 4 + bb_agg['STATUS_5_SUM'] ^ 5)
    bb_agg.drop(['STATUS_1_SUM', 'STATUS_2_SUM', 'STATUS_3_SUM', 'STATUS_4_SUM', 'STATUS_5_SUM'], axis=1, inplace=True)
    del bb
    bureau = pd.read_csv(folder / 'bureau.csv')
    bureau_and_bb = bureau.join(bb_agg, how='left', on='SK_ID_BUREAU')
    bureau_and_bb['CREDIT_TYPE'] = bureau_and_bb['CREDIT_TYPE'].replace(
        ['Car loan', 'Mortgage', 'Microloan', 'Loan for business development', 'Another type of loan',
         'Unknown type of loan', 'Loan for working capital replenishment',
         "Loan for purchase of shares (margin lending)", 'Cash loan (non-earmarked)', 'Real estate loan',
         "Loan for the purchase of equipment", "Interbank credit", "Mobile operator loan"], 'Rare')
    bureau_and_bb['CREDIT_ACTIVE'] = bureau_and_bb['CREDIT_ACTIVE'].replace(['Bad debt', 'Sold'], 'Active')
    bureau_and_bb = pd.get_dummies(bureau_and_bb, columns=["CREDIT_TYPE", "CREDIT_ACTIVE"])
    bureau_and_bb.drop(["SK_ID_BUREAU", "CREDIT_CURRENCY"], inplace=True, axis=1)
    bureau_and_bb["NEW_MONTHS_CREDIT"] = round((bureau_and_bb.DAYS_CREDIT_ENDDATE - bureau_and_bb.DAYS_CREDIT) / 30)
    agg_list = {
        "SK_ID_CURR": ["count"],
        "DAYS_CREDIT": ["min", "max"],
        "CREDIT_DAY_OVERDUE": ["sum", "mean", "max"],
        "DAYS_CREDIT_ENDDATE": ["max", "min"],
        "DAYS_ENDDATE_FACT": ["max", "min"],
        "AMT_CREDIT_MAX_OVERDUE": ["mean", "max", "min"],
        "CNT_CREDIT_PROLONG": ["sum", "mean", "max", "min"],
        "AMT_CREDIT_SUM": ["mean", "max", "min"],
        "AMT_CREDIT_SUM_DEBT": ["sum", "mean", "max"],
        "AMT_CREDIT_SUM_LIMIT": ["sum", "mean", "max"],
        'AMT_CREDIT_SUM_OVERDUE': ["sum", "mean", "max"],
        'DAYS_CREDIT_UPDATE': ["max", "min"],
        'AMT_ANNUITY': ["sum", "mean"],
        'MONTHS_BALANCE_COUNT': ["sum"],
        'STATUS_0_SUM': ["sum"],
        'STATUS_0_MEAN': ["mean"],
        'STATUS_C_SUM': ["sum"],
        'STATUS_C_MEAN': ["mean"],
        'CREDIT_ACTIVE_Active': ["sum", "mean"],
        'CREDIT_ACTIVE_Closed': ["sum", "mean"],
        'CREDIT_TYPE_Rare': ["sum", "mean"],
        'CREDIT_TYPE_Consumer credit': ["sum", "mean"],
        'CREDIT_TYPE_Credit card': ["sum", "mean"],
        "NEW_MONTHS_CREDIT": ["count", "sum", "mean", "max", "min"]}
    bureau_and_bb_agg = bureau_and_bb.groupby("SK_ID_CURR").agg(agg_list).reset_index()
    bureau_and_bb_agg.columns = pd.Index(["BB_" + col[0] + "_" + col[1].upper() for col in bureau_and_bb_agg.columns.tolist()])
    bureau_and_bb_agg["BB_NEW_AMT_CREDIT_SUM_RANGE"] = bureau_and_bb_agg["BB_AMT_CREDIT_SUM_MAX"] - bureau_and_bb_agg["BB_AMT_CREDIT_SUM_MIN"]
    bureau_and_bb_agg["BB_NEW_DAYS_CREDIT_RANGE"] = round((bureau_and_bb_agg["BB_DAYS_CREDIT_MAX"] - bureau_and_bb_agg["BB_DAYS_CREDIT_MIN"]) / (30 * bureau_and_bb_agg["BB_SK_ID_CURR_COUNT"]))
    agg_list = {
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
        'CNT_CREDIT_PROLONG': ['sum']
    }
    active = bureau_and_bb[bureau_and_bb['CREDIT_ACTIVE_Active'] == 1]
    active_agg = active.groupby('SK_ID_CURR').agg(agg_list)
    active_agg.columns = pd.Index(['BB_NEW_ACTIVE_' + e[0] + "_" + e[1].upper() for e in active_agg.columns.tolist()])
    bureau_and_bb_agg.rename(columns={'BB_SK_ID_CURR_': 'SK_ID_CURR'}, inplace=True)
    bureau_and_bb_agg = bureau_and_bb_agg.join(active_agg, how='left', on='SK_ID_CURR')
    closed = bureau_and_bb[bureau_and_bb['CREDIT_ACTIVE_Closed'] == 1]
    closed_agg = closed.groupby('SK_ID_CURR').agg(agg_list)
    closed_agg.columns = pd.Index(['BB_NEW_CLOSED_' + e[0] + "_" + e[1].upper() for e in closed_agg.columns.tolist()])
    bureau_and_bb_agg = bureau_and_bb_agg.join(closed_agg, how='left', on='SK_ID_CURR')
    return bureau_and_bb_agg


def installments_payments(folder: Path) -> tuple[dict[str, Any], pd.DataFrame]:
    ins = pd.read_csv(folder / 'installments_payments.csv')
    ins['NEW_DAYS_PAID_EARLIER'] = ins['DAYS_INSTALMENT'] - ins['DAYS_ENTRY_PAYMENT']
    ins['NEW_NUM_PAID_LATER'] = ins['NEW_DAYS_PAID_EARLIER'].map(lambda x: 1 if x < 0 else 0)
    agg_list = {'NUM_INSTALMENT_VERSION': ['nunique'],
                'NUM_INSTALMENT_NUMBER': 'max',
                'DAYS_INSTALMENT': ['min', 'max'],
                'DAYS_ENTRY_PAYMENT': ['min', 'max'],
                'AMT_INSTALMENT': ['min', 'max', 'sum', 'mean'],
                'AMT_PAYMENT': ['min', 'max', 'sum', 'mean'],
                'NEW_DAYS_PAID_EARLIER': 'mean',
                'NEW_NUM_PAID_LATER': 'sum'}
    ins_agg = ins.groupby('SK_ID_PREV').agg(agg_list)
    ins_agg.columns = pd.Index(["INS_" + e[0] + '_' + e[1].upper() for e in ins_agg.columns.tolist()])
    ins_agg.drop(['INS_DAYS_INSTALMENT_MIN', 'INS_DAYS_INSTALMENT_MAX',
                  'INS_DAYS_ENTRY_PAYMENT_MIN', 'INS_DAYS_ENTRY_PAYMENT_MAX'], axis=1, inplace=True)
    ins_agg['INS_NEW_PAYMENT_PERC'] = ins_agg['INS_AMT_PAYMENT_SUM'] / ins_agg['INS_AMT_INSTALMENT_SUM']
    ins_agg['INS_NEW_PAYMENT_DIFF'] = ins_agg['INS_AMT_INSTALMENT_SUM'] - ins_agg['INS_AMT_PAYMENT_SUM']
    agg_list_previous_application: dict[str, Any] = {}
    for col in ins_agg.columns:
        agg_list_previous_application[col] = ['mean', "min", "max", "sum"]
    ins_agg.reset_index(inplace=True)
    return agg_list_previous_application, ins_agg


def pos_cash_balance(folder: Path, agg_list_previous_application: dict[str, Any]) -> tuple[dict[str, Any], pd.DataFrame]:
    pos = pd.read_csv(folder / 'POS_CASH_balance.csv')
    pos = pd.get_dummies(pos, columns=['NAME_CONTRACT_STATUS'], dummy_na=True)
    agg_list = {'MONTHS_BALANCE': ['min', 'max'],
                'CNT_INSTALMENT': ['min', 'max'],
                'CNT_INSTALMENT_FUTURE': ['min', 'max'],
                'SK_DPD': ['max', 'mean'],
                'SK_DPD_DEF': ['max', 'mean'],
                'NAME_CONTRACT_STATUS_Active': 'sum',
                'NAME_CONTRACT_STATUS_Amortized debt': 'sum',
                'NAME_CONTRACT_STATUS_Approved': 'sum',
                'NAME_CONTRACT_STATUS_Canceled': 'sum',
                'NAME_CONTRACT_STATUS_Completed': 'sum',
                'NAME_CONTRACT_STATUS_Demand': 'sum',
                'NAME_CONTRACT_STATUS_Returned to the store': 'sum',
                'NAME_CONTRACT_STATUS_Signed': 'sum',
                'NAME_CONTRACT_STATUS_XNA': 'sum',
                'NAME_CONTRACT_STATUS_nan': 'sum'}
    pos_agg = pos.groupby('SK_ID_PREV').agg(agg_list)
    pos_agg.columns = pd.Index(["POS_" + e[0] + '_' + e[1].upper() for e in pos_agg.columns.tolist()])
    pos_agg['POS_NEW_IS_CREDIT_NOT_COMPLETED_ON_TIME'] = (pos_agg['POS_CNT_INSTALMENT_FUTURE_MIN'] == 0) & (pos_agg['POS_NAME_CONTRACT_STATUS_Completed_SUM'] == 0)
    pos_agg['POS_NEW_IS_CREDIT_NOT_COMPLETED_ON_TIME'] = pos_agg['POS_NEW_IS_CREDIT_NOT_COMPLETED_ON_TIME'].astype(int)
    pos_agg.drop(['POS_NAME_CONTRACT_STATUS_Approved_SUM', 'POS_NAME_CONTRACT_STATUS_Amortized debt_SUM',
                  'POS_NAME_CONTRACT_STATUS_Canceled_SUM', 'POS_NAME_CONTRACT_STATUS_Returned to the store_SUM',
                  'POS_NAME_CONTRACT_STATUS_Signed_SUM', 'POS_NAME_CONTRACT_STATUS_XNA_SUM',
                  'POS_NAME_CONTRACT_STATUS_nan_SUM'], axis=1, inplace=True)
    for col in pos_agg.columns:
        agg_list_previous_application[col] = ['mean', "min", "max", "sum"]
    pos_agg.reset_index(inplace=True)
    return agg_list_previous_application, pos_agg


def _geciken_gun_hesapla(DPD: pd.Series) -> int:
    x = DPD.tolist()
    c = 0
    for i, j in enumerate(x):
        if j != 0:
            c += 1
    return c


def _f(min_pay: pd.Series, total_pay: pd.Series) -> float:
    M = min_pay.tolist()
    T = total_pay.tolist()
    P = len(M)
    c = 0
    for i in range(len(M)):
        if T[i] < M[i]:
            c += 1
    return (100 * c) / P


def credit_card_balance(folder: Path) -> pd.DataFrame:
    CCB = pd.read_csv(folder / 'credit_card_balance.csv')
    # uint8 as pandas 1.x made them: bool dummies give object min/max that LightGBM refuses.
    CCB = pd.get_dummies(CCB, columns=['NAME_CONTRACT_STATUS'], dtype=np.uint8)
    dropthis = ['NAME_CONTRACT_STATUS_Approved', 'NAME_CONTRACT_STATUS_Demand',
                'NAME_CONTRACT_STATUS_Refused', 'NAME_CONTRACT_STATUS_Sent proposal',
                'NAME_CONTRACT_STATUS_Signed']
    CCB = CCB.drop(dropthis, axis=1)
    grp = CCB.groupby(by=['SK_ID_CURR'])['SK_ID_PREV'].nunique().reset_index().rename(index=str, columns={'SK_ID_PREV': 'NUMBER_OF_LOANS_PER_CUSTOMER'})
    CCB = CCB.merge(grp, on=['SK_ID_CURR'], how='left')
    grp = CCB.groupby(by=['SK_ID_CURR', 'SK_ID_PREV'])['CNT_INSTALMENT_MATURE_CUM'].max().reset_index().rename(index=str, columns={'CNT_INSTALMENT_MATURE_CUM': 'NUMBER_OF_INSTALMENTS'})
    grp1 = grp.groupby(by=['SK_ID_CURR'])['NUMBER_OF_INSTALMENTS'].sum().reset_index().rename(index=str, columns={'NUMBER_OF_INSTALMENTS': 'TOTAL_INSTALMENTS_OF_ALL_LOANS'})
    CCB = CCB.merge(grp1, on=['SK_ID_CURR'], how='left')
    CCB['INSTALLMENTS_PER_LOAN'] = (CCB['TOTAL_INSTALMENTS_OF_ALL_LOANS'] / CCB['NUMBER_OF_LOANS_PER_CUSTOMER']).astype('uint32')
    grp = CCB.groupby(by=['SK_ID_CURR', 'SK_ID_PREV']).apply(lambda x: _geciken_gun_hesapla(x.SK_DPD)).reset_index().rename(index=str, columns={0: 'NUMBER_OF_DPD'})
    grp1 = grp.groupby(by=['SK_ID_CURR'])['NUMBER_OF_DPD'].mean().reset_index().rename(index=str, columns={'NUMBER_OF_DPD': 'DPD_COUNT'})
    CCB = CCB.merge(grp1, on=['SK_ID_CURR'], how='left')
    grp = CCB.groupby(by=['SK_ID_CURR']).apply(lambda x: _f(x.AMT_INST_MIN_REGULARITY, x.AMT_PAYMENT_CURRENT)).reset_index().rename(index=str, columns={0: 'PERCENTAGE_MIN_MISSED_PAYMENTS'})
    CCB = CCB.merge(grp, on=['SK_ID_CURR'], how='left')
    grp = CCB.groupby(by=['SK_ID_CURR'])['AMT_DRAWINGS_ATM_CURRENT'].sum().reset_index().rename(index=str, columns={'AMT_DRAWINGS_ATM_CURRENT': 'DRAWINGS_ATM'})
    CCB = CCB.merge(grp, on=['SK_ID_CURR'], how='left')
    grp = CCB.groupby(by=['SK_ID_CURR'])['AMT_DRAWINGS_CURRENT'].sum().reset_index().rename(index=str, columns={'AMT_DRAWINGS_CURRENT': 'DRAWINGS_TOTAL'})
    CCB = CCB.merge(grp, on=['SK_ID_CURR'], how='left')
    CCB['CASH_CARD_RATIO1'] = (CCB['DRAWINGS_ATM'] / CCB['DRAWINGS_TOTAL']) * 100
    del CCB['DRAWINGS_ATM']
    del CCB['DRAWINGS_TOTAL']
    grp = CCB.groupby(by=['SK_ID_CURR'])['CASH_CARD_RATIO1'].mean().reset_index().rename(index=str, columns={'CASH_CARD_RATIO1': 'CASH_CARD_RATIO'})
    CCB = CCB.merge(grp, on=['SK_ID_CURR'], how='left')
    grp = CCB.groupby(by=['SK_ID_CURR'])['AMT_DRAWINGS_CURRENT'].sum().reset_index().rename(index=str, columns={'AMT_DRAWINGS_CURRENT': 'TOTAL_DRAWINGS'})
    CCB = CCB.merge(grp, on=['SK_ID_CURR'], how='left')
    grp = CCB.groupby(by=['SK_ID_CURR'])['CNT_DRAWINGS_CURRENT'].sum().reset_index().rename(index=str, columns={'CNT_DRAWINGS_CURRENT': 'NUMBER_OF_DRAWINGS'})
    CCB = CCB.merge(grp, on=['SK_ID_CURR'], how='left')
    CCB['DRAWINGS_RATIO1'] = (CCB['TOTAL_DRAWINGS'] / CCB['NUMBER_OF_DRAWINGS']) * 100
    del CCB['TOTAL_DRAWINGS']
    del CCB['NUMBER_OF_DRAWINGS']
    grp = CCB.groupby(by=['SK_ID_CURR'])['DRAWINGS_RATIO1'].mean().reset_index().rename(index=str, columns={'DRAWINGS_RATIO1': 'DRAWINGS_RATIO'})
    CCB = CCB.merge(grp, on=['SK_ID_CURR'], how='left')
    del CCB['DRAWINGS_RATIO1']
    # The author's CC_COUNT aligns a per-client size by row label and is never aggregated.
    CCB['CC_COUNT'] = CCB.groupby('SK_ID_CURR').size()
    CCB_agg = CCB.groupby('SK_ID_CURR').agg({
        'MONTHS_BALANCE': ["sum", "mean"],
        'AMT_BALANCE': ["sum", "mean", "min", "max"],
        'AMT_CREDIT_LIMIT_ACTUAL': ["sum", "mean"],
        'AMT_DRAWINGS_ATM_CURRENT': ["sum", "mean", "min", "max"],
        'AMT_DRAWINGS_CURRENT': ["sum", "mean", "min", "max"],
        'AMT_DRAWINGS_OTHER_CURRENT': ["sum", "mean", "min", "max"],
        'AMT_DRAWINGS_POS_CURRENT': ["sum", "mean", "min", "max"],
        'AMT_INST_MIN_REGULARITY': ["sum", "mean", "min", "max"],
        'AMT_PAYMENT_CURRENT': ["sum", "mean", "min", "max"],
        'AMT_PAYMENT_TOTAL_CURRENT': ["sum", "mean", "min", "max"],
        'AMT_RECEIVABLE_PRINCIPAL': ["sum", "mean", "min", "max"],
        'AMT_RECIVABLE': ["sum", "mean", "min", "max"],
        'AMT_TOTAL_RECEIVABLE': ["sum", "mean", "min", "max"],
        'CNT_DRAWINGS_ATM_CURRENT': ["sum", "mean"],
        'CNT_DRAWINGS_CURRENT': ["sum", "mean", "max"],
        'CNT_DRAWINGS_OTHER_CURRENT': ["mean", "max"],
        'CNT_DRAWINGS_POS_CURRENT': ["sum", "mean", "max"],
        'CNT_INSTALMENT_MATURE_CUM': ["sum", "mean", "max", "min"],
        'SK_DPD': ["sum", "mean", "max"],
        'SK_DPD_DEF': ["sum", "mean", "max"],
        'NAME_CONTRACT_STATUS_Active': ["sum", "mean", "min", "max"],
        'INSTALLMENTS_PER_LOAN': ["sum", "mean", "min", "max"],
        'NUMBER_OF_LOANS_PER_CUSTOMER': ["mean"],
        'DPD_COUNT': ["mean"],
        'PERCENTAGE_MIN_MISSED_PAYMENTS': ["mean"],
        'CASH_CARD_RATIO': ["mean"],
        'DRAWINGS_RATIO': ["mean"]})
    CCB_agg.columns = pd.Index(['CCB_' + e[0] + "_" + e[1].upper() for e in CCB_agg.columns.tolist()])
    CCB_agg.reset_index(inplace=True)
    return CCB_agg


PREV_DUMMY_AGGS = [
    "NAME_CONTRACT_TYPE_Cash loans", "NAME_CONTRACT_TYPE_Consumer loans", "NAME_CONTRACT_TYPE_Revolving loans",
    "NAME_CONTRACT_TYPE_XNA", "WEEKDAY_APPR_PROCESS_START_WEEKEND", "WEEKDAY_APPR_PROCESS_START_WEEK_DAY",
    "HOUR_APPR_PROCESS_START_off_hours", "HOUR_APPR_PROCESS_START_working_hours", "FLAG_LAST_APPL_PER_CONTRACT_N",
    "FLAG_LAST_APPL_PER_CONTRACT_Y", "NAME_CASH_LOAN_PURPOSE_Building a house or an annex",
    "NAME_CASH_LOAN_PURPOSE_Business development", "NAME_CASH_LOAN_PURPOSE_Buying a garage",
    "NAME_CASH_LOAN_PURPOSE_Buying a holiday home / land", "NAME_CASH_LOAN_PURPOSE_Buying a home",
    "NAME_CASH_LOAN_PURPOSE_Buying a new car", "NAME_CASH_LOAN_PURPOSE_Buying a used car",
    "NAME_CASH_LOAN_PURPOSE_Car repairs", "NAME_CASH_LOAN_PURPOSE_Education", "NAME_CASH_LOAN_PURPOSE_Everyday expenses",
    "NAME_CASH_LOAN_PURPOSE_Furniture", "NAME_CASH_LOAN_PURPOSE_Gasification / water supply",
    "NAME_CASH_LOAN_PURPOSE_Hobby", "NAME_CASH_LOAN_PURPOSE_Journey", "NAME_CASH_LOAN_PURPOSE_Medicine",
    "NAME_CASH_LOAN_PURPOSE_Money for a third person", "NAME_CASH_LOAN_PURPOSE_Other",
    "NAME_CASH_LOAN_PURPOSE_Payments on other loans", "NAME_CASH_LOAN_PURPOSE_Purchase of electronic equipment",
    "NAME_CASH_LOAN_PURPOSE_Refusal to name the goal", "NAME_CASH_LOAN_PURPOSE_Repairs",
    "NAME_CASH_LOAN_PURPOSE_Urgent needs", "NAME_CASH_LOAN_PURPOSE_Wedding / gift / holiday",
    "NAME_CASH_LOAN_PURPOSE_XAP", "NAME_CASH_LOAN_PURPOSE_XNA", "NAME_CONTRACT_STATUS_Approved",
    "NAME_CONTRACT_STATUS_Canceled", "NAME_CONTRACT_STATUS_Refused", "NAME_CONTRACT_STATUS_Unused offer",
    "NAME_PAYMENT_TYPE_Cash through the bank", "NAME_PAYMENT_TYPE_Cashless from the account of the employer",
    "NAME_PAYMENT_TYPE_Non-cash from your account", "NAME_PAYMENT_TYPE_XNA", "CODE_REJECT_REASON_CLIENT",
    "CODE_REJECT_REASON_HC", "CODE_REJECT_REASON_LIMIT", "CODE_REJECT_REASON_SCO", "CODE_REJECT_REASON_SCOFR",
    "CODE_REJECT_REASON_SYSTEM", "CODE_REJECT_REASON_VERIF", "CODE_REJECT_REASON_XAP", "CODE_REJECT_REASON_XNA",
    "NAME_TYPE_SUITE_alone", "NAME_TYPE_SUITE_not_alone", "NAME_CLIENT_TYPE_New", "NAME_CLIENT_TYPE_Refreshed",
    "NAME_CLIENT_TYPE_Repeater", "NAME_CLIENT_TYPE_XNA", "NAME_GOODS_CATEGORY_Audio/Video",
    "NAME_GOODS_CATEGORY_Clothing and Accessories", "NAME_GOODS_CATEGORY_Computers",
    "NAME_GOODS_CATEGORY_Construction Materials", "NAME_GOODS_CATEGORY_Consumer Electronics",
    "NAME_GOODS_CATEGORY_Furniture", "NAME_GOODS_CATEGORY_Mobile", "NAME_GOODS_CATEGORY_Photo / Cinema Equipment",
    "NAME_GOODS_CATEGORY_XNA", "NAME_GOODS_CATEGORY_others", "NAME_PORTFOLIO_Cards", "NAME_PORTFOLIO_Cars",
    "NAME_PORTFOLIO_Cash", "NAME_PORTFOLIO_POS", "NAME_PORTFOLIO_XNA", "NAME_PRODUCT_TYPE_XNA",
    "NAME_PRODUCT_TYPE_walk-in", "NAME_PRODUCT_TYPE_x-sell", "CHANNEL_TYPE_AP+ (Cash loan)", "CHANNEL_TYPE_Car dealer",
    "CHANNEL_TYPE_Channel of corporate sales", "CHANNEL_TYPE_Contact center", "CHANNEL_TYPE_Country-wide",
    "CHANNEL_TYPE_Credit and cash offices", "CHANNEL_TYPE_Regional / Local", "CHANNEL_TYPE_Stone",
    "NAME_SELLER_INDUSTRY_Clothing", "NAME_SELLER_INDUSTRY_Connectivity", "NAME_SELLER_INDUSTRY_Construction",
    "NAME_SELLER_INDUSTRY_Consumer electronics", "NAME_SELLER_INDUSTRY_Furniture", "NAME_SELLER_INDUSTRY_Industry",
    "NAME_SELLER_INDUSTRY_XNA", "NAME_SELLER_INDUSTRY_others", "NAME_YIELD_GROUP_XNA", "NAME_YIELD_GROUP_high",
    "NAME_YIELD_GROUP_low_action", "NAME_YIELD_GROUP_low_normal", "NAME_YIELD_GROUP_middle",
    "NEW_CHURN_PREV_0", "NEW_CHURN_PREV_1", "NEW_CHURN_PREV_NaN"]


def previous_application(folder: Path, agg_list_previous_application: dict[str, Any]) -> tuple[dict[str, Any], pd.DataFrame]:
    df_prev = pd.read_csv(folder / 'previous_application.csv')
    df_prev["WEEKDAY_APPR_PROCESS_START"] = df_prev["WEEKDAY_APPR_PROCESS_START"].replace(['MONDAY', 'TUESDAY', 'WEDNESDAY', 'THURSDAY', 'FRIDAY'], 'WEEK_DAY')
    df_prev["WEEKDAY_APPR_PROCESS_START"] = df_prev["WEEKDAY_APPR_PROCESS_START"].replace(['SATURDAY', 'SUNDAY'], 'WEEKEND')
    a = [8, 9, 10, 11, 12, 13, 14, 15, 16, 17]
    df_prev["HOUR_APPR_PROCESS_START"] = df_prev["HOUR_APPR_PROCESS_START"].replace(a, 'working_hours')
    b = [18, 19, 20, 21, 22, 23, 0, 1, 2, 3, 4, 5, 6, 7]
    df_prev["HOUR_APPR_PROCESS_START"] = df_prev["HOUR_APPR_PROCESS_START"].replace(b, 'off_hours')
    df_prev["DAYS_DECISION"] = [1 if abs(i / (12 * 30)) <= 1 else 0 for i in df_prev.DAYS_DECISION]
    df_prev["NAME_TYPE_SUITE"] = df_prev["NAME_TYPE_SUITE"].replace('Unaccompanied', 'alone')
    b = ['Family', 'Spouse, partner', 'Children', 'Other_B', 'Other_A', 'Group of people']
    df_prev["NAME_TYPE_SUITE"] = df_prev["NAME_TYPE_SUITE"].replace(b, 'not_alone')
    a = ['Auto Accessories', 'Jewelry', 'Homewares', 'Medical Supplies', 'Vehicles', 'Sport and Leisure',
         'Gardening', 'Other', 'Office Appliances', 'Tourism', 'Medicine', 'Direct Sales', 'Fitness', 'Additional Service',
         'Education', 'Weapon', 'Insurance', 'House Construction', 'Animals']
    df_prev["NAME_GOODS_CATEGORY"] = df_prev["NAME_GOODS_CATEGORY"].replace(a, 'others')
    a = ['Auto technology', 'Jewelry', 'MLM partners', 'Tourism']
    df_prev["NAME_SELLER_INDUSTRY"] = df_prev["NAME_SELLER_INDUSTRY"].replace(a, 'others')
    df_prev["LOAN_RATE"] = df_prev.AMT_APPLICATION / df_prev.AMT_CREDIT
    df_prev["NEW_LOAN_RATE"] = df_prev.AMT_APPLICATION / df_prev.AMT_CREDIT
    k = df_prev.DAYS_LAST_DUE_1ST_VERSION - df_prev.DAYS_LAST_DUE
    df_prev["NEW_CHURN_PREV"] = [1 if i >= 0 else (0 if i < 0 else "NaN") for i in k]
    # The author's df_prev[mask]['NEW_INSURANCE'] = np.nan writes into a copy: a no-op, left out.
    df_prev['sigorta_miktari'] = df_prev['AMT_CREDIT'] - df_prev['AMT_GOODS_PRICE']
    df_prev["NEW_INSURANCE"] = df_prev['sigorta_miktari'].apply(lambda x: 1 if x > 0 else (0 if x <= 0 else np.nan))
    df_prev.drop('sigorta_miktari', axis=1, inplace=True)
    drop_list = ['AMT_DOWN_PAYMENT', 'SELLERPLACE_AREA', 'CNT_PAYMENT', 'PRODUCT_COMBINATION', 'DAYS_FIRST_DRAWING', 'DAYS_FIRST_DUE',
                 'DAYS_LAST_DUE_1ST_VERSION', 'DAYS_LAST_DUE', 'DAYS_TERMINATION', 'NFLAG_INSURED_ON_APPROVAL']
    df_prev.drop(drop_list, axis=1, inplace=True)
    category_columns = _text_columns(df_prev)
    df_prev = pd.get_dummies(df_prev, columns=category_columns)
    prev_agg_list: dict[str, Any] = {"SK_ID_CURR": ["count"],
                                     "AMT_ANNUITY": ["max"],
                                     "AMT_APPLICATION": ["min", "mean", "max"],
                                     "AMT_CREDIT": ["max"],
                                     "AMT_GOODS_PRICE": ["sum", "mean"],
                                     "NFLAG_LAST_APPL_IN_DAY": ["sum", "mean"],
                                     "RATE_DOWN_PAYMENT": ["sum", "mean"],
                                     "RATE_INTEREST_PRIMARY": ["sum", "mean"],
                                     "RATE_INTEREST_PRIVILEGED": ["sum", "mean"],
                                     "DAYS_DECISION": ["sum"],
                                     "NEW_LOAN_RATE": ["sum", "mean", "min", "max"],
                                     "NEW_INSURANCE": ["sum", "mean"]}
    for name in PREV_DUMMY_AGGS:
        prev_agg_list[name] = ["sum", "mean"]
    prev_agg_list.update(agg_list_previous_application)
    return prev_agg_list, df_prev


def side_features(folder: Path) -> pd.DataFrame:
    """Cell 24 without the application: the per-client tables merged in the author's order."""
    bureau_and_bb_agg = bureau_bb(folder)
    agg_list_previous_application, ins_agg = installments_payments(folder)
    agg_list_previous_application, pos_agg = pos_cash_balance(folder, agg_list_previous_application)
    CCB_agg = credit_card_balance(folder)
    prev_agg_list, df_prev = previous_application(folder, agg_list_previous_application)
    df_prev_ins = df_prev.merge(ins_agg, how='left', on='SK_ID_PREV')
    df_prev_ins_pos = df_prev_ins.merge(pos_agg, how='left', on='SK_ID_PREV')
    df_prev_ins_pos_agg = df_prev_ins_pos.groupby("SK_ID_CURR").agg(prev_agg_list).reset_index()
    df_prev_ins_pos_agg.columns = pd.Index(["PREV_" + col[0] + "_" + col[1].upper() for col in df_prev_ins_pos_agg.columns.tolist()])
    df_prev_ins_pos_agg.rename(columns={"PREV_SK_ID_CURR_": "SK_ID_CURR"}, inplace=True)
    return df_prev_ins_pos_agg, CCB_agg, bureau_and_bb_agg


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    folder = Path(kaggle.frame_cli.DATA_DIR) / COMPETITION / "data"
    for table in side_features(folder):
        frame = frame.merge(table, how='left', on=KEY)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


# --- pipeline -------------------------------------------------------------------------------

def _side_columns(columns: pd.Index) -> list[str]:
    return [c for c in columns if str(c).startswith(SIDE_PREFIXES)]


class AuthorApplication(BaseEstimator, TransformerMixin):
    """Cell 9 over every row given (training part and holdout together), then cells 24 and 31."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorApplication":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        side = _side_columns(X.columns)
        df = X.drop(columns=side)
        lbe = LabelEncoder()
        for col in ['CODE_GENDER', 'FLAG_OWN_CAR', 'FLAG_OWN_REALTY']:
            df[col] = lbe.fit_transform(df[col])
        df = pd.get_dummies(df, dummy_na=True)
        df['DAYS_EMPLOYED'] = df['DAYS_EMPLOYED'].replace(365243, np.nan)
        df['NEW_DAYS_EMPLOYED_PERC'] = df['DAYS_EMPLOYED'] / df['DAYS_BIRTH']
        df['NEW_INCOME_CREDIT_PERC'] = df['AMT_INCOME_TOTAL'] / df['AMT_CREDIT']
        df['NEW_INCOME_PER_PERSON'] = df['AMT_INCOME_TOTAL'] / df['CNT_FAM_MEMBERS']
        df['NEW_ANNUITY_INCOME_PERC'] = df['AMT_ANNUITY'] / df['AMT_INCOME_TOTAL']
        df['NEW_PAYMENT_RATE'] = df['AMT_ANNUITY'] / df['AMT_CREDIT']
        df.columns = pd.Index(["APP_" + col for col in df.columns.tolist()])
        df.rename(columns={"APP_SK_ID_CURR": "SK_ID_CURR"}, inplace=True)
        all_data = pd.concat([df, X[side]], axis=1)
        all_data.columns = ["".join(c if c.isalnum() else "_" for c in str(x)) for x in all_data.columns]
        return all_data.drop(columns=["SK_ID_CURR"])


# LightGBM's own seeds when no `seed` is given (they appear in a model dump); the author
# sets none, so run seed s moves each by s and seed 0 is the author's run (e70.note).
LIGHTGBM_DEFAULT_SEEDS = {"data_random_seed": 1, "feature_fraction_seed": 2, "bagging_seed": 3,
                          "drop_seed": 4, "objective_seed": 5, "extra_seed": 6}


def _library_default_seeds_plus(offset: int) -> dict[str, int]:
    return {name: seed + offset for name, seed in LIGHTGBM_DEFAULT_SEEDS.items()}


class FoldAveragedLightGBM(ClassifierMixin, BaseEstimator):
    """Cell 31: one early-stopped LightGBM per fold of KFold(10, 1001), test scores averaged."""

    def __init__(self, n_splits: int = 10, fold_seed: int = 1001, random_state: int = 0,
                 num_leaves: int = 34, max_depth: int = 8) -> None:
        self.n_splits = n_splits
        self.fold_seed = fold_seed
        self.random_state = random_state
        self.num_leaves = num_leaves
        self.max_depth = max_depth

    def fit(self, X: pd.DataFrame, y: Any) -> "FoldAveragedLightGBM":
        y = pd.Series(np.asarray(y), index=X.index)
        self.classes_ = np.unique(y)
        folds = KFold(n_splits=self.n_splits, shuffle=True, random_state=self.fold_seed)
        self.models_ = []
        for train_idx, valid_idx in folds.split(X, y):
            train_x, train_y = X.iloc[train_idx], y.iloc[train_idx]
            valid_x, valid_y = X.iloc[valid_idx], y.iloc[valid_idx]
            clf = LGBMClassifier(
                n_jobs=N_JOBS,
                n_estimators=10000,
                learning_rate=0.02,
                num_leaves=self.num_leaves,
                colsample_bytree=0.9497036,
                subsample=0.8715623,
                max_depth=self.max_depth,
                reg_alpha=0.041545473,
                reg_lambda=0.0735294,
                min_split_gain=0.0222415,
                min_child_weight=39.3259775,
                silent=-1,
                **_library_default_seeds_plus(self.random_state),
                verbose=-1, )
            clf.fit(train_x, train_y, eval_set=[(train_x, train_y), (valid_x, valid_y)],
                    eval_metric='auc', callbacks=[early_stopping(200, verbose=False)])
            self.models_.append(clf)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        sub_preds = np.zeros(X.shape[0])
        for clf in self.models_:
            sub_preds += clf.predict_proba(X, num_iteration=clf.best_iteration_)[:, 1] / self.n_splits
        return np.column_stack([1 - sub_preds, sub_preds])

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.classes_[(self.predict_proba(X)[:, 1] >= 0.5).astype(int)]


def build_pipeline() -> Pipeline:
    return Pipeline([("application", AuthorApplication()), ("model", FoldAveragedLightGBM())])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    pipeline = pipeline.set_params(model__random_state=model_seed)
    train, held = frame.loc[~test], frame.loc[test]
    # Cell 9 drops the XNA rows of train and test together, before any encoding.
    both = pd.concat([train, held])
    both = both[both['CODE_GENDER'] != 'XNA']
    is_train = both.index.isin(train.index)
    prepare, model = pipeline[:-1], pipeline.steps[-1][1]
    features = prepare.fit_transform(both.drop(columns=[TARGET]))
    model.fit(features[is_train], both.loc[is_train, TARGET])
    held_rows = features[~is_train]
    probabilities = model.predict_proba(held_rows)[:, 1]
    truth = both.loc[~is_train, TARGET]
    metric = roc_auc_score(truth, probabilities)
    labels = kaggle.labels_at_share(probabilities, float(both.loc[is_train, TARGET].mean()))
    return RunResult(float(metric), held_rows.index.to_numpy(), labels)
