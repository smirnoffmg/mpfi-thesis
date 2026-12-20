"""CES adapter: Kaggle kernel ashishpatel26/home-credit-default-analysis (E70, transfer of 06.11.2026).

home-credit-default-risk: whether a client will have payment difficulties. The
notebook's model re-expressed as a scikit-learn Pipeline; the notebook is not executed.
Cell numbers are those of home-credit-default-analysis.ipynb.

  frame    — application_train (the competition frame, `ces_runner.kaggle`) joined by
             SK_ID_CURR with the author's per-client aggregates of the five side tables,
             computed by the author's functions over the whole side tables as the
             notebook reads them: bureau + bureau_balance (cell 7, which redefines the
             identical cell 4; "BURO_", "ACT_", "CLS_"), previous_application (cell 5;
             "PREV_", "APR_", "REF_"), POS_CASH_balance (cell 6; "POS_"),
             installments_payments (cell 8; "INS_"), credit_card_balance (cell 9; "CC_"),
             joined in the order of main() (cell 12). They are per-client aggregates of
             the author's data, fitted to nothing, so they are columns of the frame, as in
             the accepted shivamb adapter; MSS disturbs the application's own columns
             (20.10/4).
  features — application_train_test (cell 3) over the training part and the holdout
             together, as the author appends train and test: the column `index` from
             reset_index (each row's position in its own part), pd.factorize of
             CODE_GENDER, FLAG_OWN_CAR, FLAG_OWN_REALTY, get_dummies of the text columns
             with a NaN column (cell 2), DAYS_EMPLOYED 365243 -> NaN, four ratios; then the
             side columns. Features are every column but TARGET and the SK_ID keys (cell 10).
  model    — kfold_lightgbm (cell 10): StratifiedKFold(5, shuffle, random_state 1001); in
             each fold LGBMClassifier (nthread 4, 10000 trees, lr 0.02, 34 leaves,
             colsample_bytree 0.9497036, subsample 0.8715623, max_depth 8, reg_alpha
             0.041545473, reg_lambda 0.0735294, min_split_gain 0.0222415, min_child_weight
             39.3259775, silent -1, verbose -1) with eval_set (fold train, fold valid), AUC,
             early stopping after 100 rounds; the holdout score is the sum of the five
             folds' predict_proba at their best iteration, each divided by 5.

Seeds: the author leaves LightGBM's seeds at the library defaults (data_random_seed 1,
feature_fraction_seed 2, bagging_seed 3, drop_seed 4, objective_seed 5, extra_seed 6);
a run with model seed s sets each to its default + s, so seed 0 is the author's run.
The fold seed 1001 is the author's and stays fixed.

Behaviour on today's libraries (20.10/7), the same as the E71 check gives the original:
text columns are pandas 3 strings, so the one-hot test also takes string dtypes;
`replace(365243, nan, inplace=True)` on a selected column is a no-op under pandas 3
Copy-on-Write, so the result is assigned back; `df.append` is pd.concat; get_dummies
makes uint8 columns, its default before pandas 2 (bool min/max of the credit-card dummies
become object columns that LightGBM refuses); LightGBM 4 takes early stopping as a callback
and gets float matrices, since it refuses JSON characters in feature names.

Data: the frame is cached as <data_dir>/frame.parquet on first load (about 40 s).

Not carried over: out-of-fold AUC prints, feature importance and its plot (cells 10–11),
the submission file, timers.

Evaluation (20.10/2): the competition's shared holdout, metric ROC AUC, predictions are
labels at the training part's class share (20.10/5).
"""

import gc
import os
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "ashishpatel26/home-credit-default-analysis"
COMPETITION = "home-credit-default-risk"
TASK = "binary"
TARGET = "TARGET"
METRIC = "roc_auc"
MSS_COLUMNS = ("DAYS_BIRTH", "DAYS_ID_PUBLISH", "DAYS_EMPLOYED")  # 20.10/4
# The LightGBM settings live inside the fold wrapper; mpfi moves them by name (PPS).
MODEL_PARAMS = ("max_depth", "num_leaves")
SPLIT_SEED = kaggle.SPLIT_SEED
KEY = "SK_ID_CURR"
SIDE_PREFIXES = ("BURO_", "ACT_", "CLS_", "PREV_", "APR_", "REF_", "POS_", "INS_", "CC_")

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))
DEFAULT_SEEDS = {"data_random_seed": 1, "feature_fraction_seed": 2, "bagging_seed": 3,
                 "drop_seed": 4, "objective_seed": 5, "extra_seed": 6}


def one_hot_encoder(df: pd.DataFrame, nan_as_category: bool = True) -> tuple[pd.DataFrame, list[str]]:
    original_columns = list(df.columns)
    categorical_columns = [col for col in df.columns
                           if df[col].dtype == 'object' or pd.api.types.is_string_dtype(df[col])]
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
    bureau.drop(columns='SK_ID_BUREAU', inplace=True)
    del bb, bb_agg
    gc.collect()
    num_aggregations = {
        'DAYS_CREDIT': ['min', 'max', 'mean', 'var'],
        'CREDIT_DAY_OVERDUE': ['max', 'mean'],
        'DAYS_CREDIT_ENDDATE': ['min', 'max', 'mean'],
        'AMT_CREDIT_MAX_OVERDUE': ['mean'],
        'CNT_CREDIT_PROLONG': ['sum'],
        'AMT_CREDIT_SUM': ['max', 'mean', 'sum'],
        'AMT_CREDIT_SUM_DEBT': ['max', 'mean', 'sum'],
        'AMT_CREDIT_SUM_OVERDUE': ['mean'],
        'AMT_CREDIT_SUM_LIMIT': ['mean', 'sum'],
        'DAYS_CREDIT_UPDATE': ['min', 'max', 'mean'],
        'AMT_ANNUITY': ['max', 'mean'],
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
    active_agg.columns = pd.Index(['ACT_' + e[0] + "_" + e[1].upper() for e in active_agg.columns.tolist()])
    bureau_agg = bureau_agg.join(active_agg, how='left', on='SK_ID_CURR')
    del active, active_agg
    gc.collect()
    closed = bureau[bureau['CREDIT_ACTIVE_Closed'] == 1]
    closed_agg = closed.groupby('SK_ID_CURR').agg(num_aggregations)
    closed_agg.columns = pd.Index(['CLS_' + e[0] + "_" + e[1].upper() for e in closed_agg.columns.tolist()])
    bureau_agg = bureau_agg.join(closed_agg, how='left', on='SK_ID_CURR')
    del closed, closed_agg, bureau
    gc.collect()
    return bureau_agg


def previous_applications(folder: Path) -> pd.DataFrame:
    prev = pd.read_csv(folder / 'previous_application.csv')
    prev, cat_cols = one_hot_encoder(prev, nan_as_category=True)
    for column in ('DAYS_FIRST_DRAWING', 'DAYS_FIRST_DUE', 'DAYS_LAST_DUE_1ST_VERSION',
                   'DAYS_LAST_DUE', 'DAYS_TERMINATION'):
        prev[column] = prev[column].replace(365243, np.nan)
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
    cat_aggregations = {cat: ['mean'] for cat in cat_cols}
    prev_agg = prev.groupby('SK_ID_CURR').agg({**num_aggregations, **cat_aggregations})
    prev_agg.columns = pd.Index(['PREV_' + e[0] + "_" + e[1].upper() for e in prev_agg.columns.tolist()])
    approved = prev[prev['NAME_CONTRACT_STATUS_Approved'] == 1]
    approved_agg = approved.groupby('SK_ID_CURR').agg(num_aggregations)
    approved_agg.columns = pd.Index(['APR_' + e[0] + "_" + e[1].upper() for e in approved_agg.columns.tolist()])
    prev_agg = prev_agg.join(approved_agg, how='left', on='SK_ID_CURR')
    refused = prev[prev['NAME_CONTRACT_STATUS_Refused'] == 1]
    refused_agg = refused.groupby('SK_ID_CURR').agg(num_aggregations)
    refused_agg.columns = pd.Index(['REF_' + e[0] + "_" + e[1].upper() for e in refused_agg.columns.tolist()])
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
    ins_agg.columns = pd.Index(['INS_' + e[0] + "_" + e[1].upper() for e in ins_agg.columns.tolist()])
    ins_agg['INS_COUNT'] = ins.groupby('SK_ID_CURR').size()
    del ins
    gc.collect()
    return ins_agg


def credit_card_balance(folder: Path) -> pd.DataFrame:
    cc = pd.read_csv(folder / 'credit_card_balance.csv')
    cc, cat_cols = one_hot_encoder(cc, nan_as_category=True)
    cc.drop(columns=['SK_ID_PREV'], inplace=True)
    cc_agg = cc.groupby('SK_ID_CURR').agg(['min', 'max', 'mean', 'sum', 'var'])
    cc_agg.columns = pd.Index(['CC_' + e[0] + "_" + e[1].upper() for e in cc_agg.columns.tolist()])
    cc_agg['CC_COUNT'] = cc.groupby('SK_ID_CURR').size()
    del cc
    gc.collect()
    return cc_agg


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    if any(str(c).startswith(SIDE_PREFIXES) for c in frame.columns):
        raise ValueError("an application column carries a side-table prefix")
    folder = Path(kaggle.frame_cli.DATA_DIR) / COMPETITION / "data"
    for build in (bureau_and_balance, previous_applications, pos_cash,
                  installments_payments, credit_card_balance):
        frame = frame.join(build(folder), how='left', on=KEY)
        gc.collect()
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def application_features(df: pd.DataFrame, nan_as_category: bool = True) -> pd.DataFrame:
    for bin_feature in ['CODE_GENDER', 'FLAG_OWN_CAR', 'FLAG_OWN_REALTY']:
        df[bin_feature], uniques = pd.factorize(df[bin_feature])
    df, cat_cols = one_hot_encoder(df, nan_as_category)
    df['DAYS_EMPLOYED'] = df['DAYS_EMPLOYED'].replace(365243, np.nan)
    df['DAYS_EMPLOYED_PERC'] = df['DAYS_EMPLOYED'] / df['DAYS_BIRTH']
    df['INCOME_CREDIT_PERC'] = df['AMT_INCOME_TOTAL'] / df['AMT_CREDIT']
    df['INCOME_PER_PERSON'] = df['AMT_INCOME_TOTAL'] / df['CNT_FAM_MEMBERS']
    df['ANNUITY_INCOME_PERC'] = df['AMT_ANNUITY'] / df['AMT_INCOME_TOTAL']
    return df


class AuthorFeatures(BaseEstimator, TransformerMixin):
    """Cell 3 over every row, the training part first and the holdout after (`first_part` rows)."""

    def __init__(self, first_part: int = 0) -> None:
        self.first_part = first_part

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorFeatures":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        side_cols = [c for c in X.columns if str(c).startswith(SIDE_PREFIXES)]
        app = X.drop(columns=side_cols)
        cut = self.first_part or len(X)
        parts = [app.iloc[:cut].reset_index(drop=True), app.iloc[cut:].reset_index(drop=True)]
        df = pd.concat(parts).reset_index()
        df = application_features(df)
        df = pd.concat([df, X[side_cols].reset_index(drop=True)], axis=1)
        feats = [f for f in df.columns if f not in ['TARGET', 'SK_ID_CURR', 'SK_ID_BUREAU', 'SK_ID_PREV']]
        return df[feats]


class KFoldLightGBM(ClassifierMixin, BaseEstimator):
    """Cell 10: five stratified folds, each LightGBM stopping early on its validation fold."""

    def __init__(self, num_folds: int = 5, fold_seed: int = 1001, random_state: int = 0,
                 max_depth: int = 8, num_leaves: int = 34) -> None:
        self.num_folds = num_folds
        self.fold_seed = fold_seed
        self.random_state = random_state
        self.max_depth = max_depth
        self.num_leaves = num_leaves

    def _classifier(self) -> LGBMClassifier:
        seeds = {k: v + self.random_state for k, v in DEFAULT_SEEDS.items()}
        return LGBMClassifier(
            nthread=N_JOBS,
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
            verbose=-1,
            **seeds,
        )

    def fit(self, X: pd.DataFrame, y: Any) -> "KFoldLightGBM":
        y = pd.Series(np.asarray(y))
        self.classes_ = np.unique(y)
        folds = StratifiedKFold(n_splits=self.num_folds, shuffle=True, random_state=self.fold_seed)
        self.models_ = []
        for train_idx, valid_idx in folds.split(X, y):
            # LightGBM 4 refuses JSON characters in feature names ("Spouse, partner").
            train_x, train_y = X.iloc[train_idx].to_numpy(dtype=float), y.iloc[train_idx]
            valid_x, valid_y = X.iloc[valid_idx].to_numpy(dtype=float), y.iloc[valid_idx]
            clf = self._classifier()
            clf.fit(train_x, train_y, eval_set=[(train_x, train_y), (valid_x, valid_y)],
                    eval_metric='auc', callbacks=[lgb.early_stopping(100, verbose=False)])
            self.models_.append(clf)
            gc.collect()
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        positive = np.zeros(X.shape[0])
        matrix = X.to_numpy(dtype=float)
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
    if "features" in pipeline.named_steps:
        pipeline.set_params(features__first_part=len(train))
    prepare, model = pipeline[:-1], pipeline.steps[-1][1]
    features = prepare.fit_transform(pd.concat([train, held]).drop(columns=[TARGET]))
    model.fit(features.iloc[:len(train)], train[TARGET].to_numpy())
    probabilities = model.predict_proba(features.iloc[len(train):])[:, 1]
    metric = roc_auc_score(held[TARGET], probabilities)
    labels = kaggle.labels_at_share(probabilities, float(train[TARGET].mean()))
    return RunResult(float(metric), held.index.to_numpy(), labels)
