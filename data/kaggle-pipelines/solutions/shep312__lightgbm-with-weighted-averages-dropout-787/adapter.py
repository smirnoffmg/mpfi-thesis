"""CES adapter: Kaggle kernel shep312/lightgbm-with-weighted-averages-dropout-787 (E70, 01.11.2026).

home-credit-default-risk: whether a client will have payment difficulties. The
kernel's model re-expressed as a scikit-learn Pipeline; the kernel is not executed.
Line numbers are those of original/lightgbm-with-weighted-averages-dropout-787.py.

  frame    — the application table joined with the author's per-client aggregates of
             the six side tables (feature_engineering, lines 69–161), kept as written:
             365243 in five day columns of previous_application set to NaN (70–74);
             count and sum of previous credits, their means, maxima and minima
             (80–88); the mode of each label-encoded text column of previous
             applications (91–96); credit-card means weighted by -1/MONTHS_BALANCE and
             the mean/max/min of those (99–105, one row per client, so all three equal
             the weighted mean); the text columns of the latest credit-card month
             (108–111); bureau means, maxima and minima (115–117); the latest
             bureau_balance month, merged on the client's MEAN SK_ID_BUREAU (120–123,
             so it hits only where the mean is a real bureau id, mostly clients with one
             bureau record — kept); POS_CASH weighted means of four columns, its
             mean/max/min and latest text columns (127–142); installment means, maxima
             and minima (146–147); row counts of four side tables (151–158). Column
             names are the author's suffixes. These are the author's data, fitted to
             nothing, so they are columns of the frame; MSS disturbs the competition's
             own columns (20.10/4).
  features — the six ratio features of the application (lines 58–67), placed after the
             application columns as the author's frame has them; SK_ID_CURR dropped
             (184–186).
  encode   — every text column label-encoded with NULL for gaps (process_dataframe,
             163–174, 189). The author encodes train and test together (178–189); here,
             as there, the encoder is fitted on the training part and the holdout at
             once, training part first.
  model    — LightGBM dart, binary, lr 0.1, min_data_in_leaf 30, 31 leaves, no depth
             limit, feature_fraction 0.5, scale_pos_weight 2, drop_rate 0.02; the text
             columns and the author's list of numeric categoricals as categorical
             features (192–204, 215–218); lgb.cv with 5 stratified folds, up to 600
             rounds, early stopping after 50 on AUC (234–240); then lgb.train for
             argmax of the mean CV AUC rounds — the index, one round fewer than the
             best (242–248).

Behaviour on today's libraries (20.10/7), the same as the E71 check gives the original:
strings are object columns, as pandas read them in 2018; group means take numeric
columns only, and group maxima and minima drop a text column where some client mixes
gaps and strings, which is what pandas 0.23 did (its fallback np.max on such a group
raised TypeError and the column was skipped); the weighted credit-card mean skips the
text column, as pandas 0.23 did; the chained in-place replace of 365243 is an assignment
(under copy-on-write the author's form changes nothing); value_counts columns are
named "count" as pandas 2 names them; LightGBM 4 takes early stopping as a callback and
disables it under dart (warning "Early stopping is not available in dart mode"), so
the CV runs all 600 rounds; CV keys carry the "valid " prefix.

The author gives LightGBM no seed (its library defaults; lgb.cv shuffles folds with
seed 0): the model seed is passed as LightGBM's seed and the CV fold seed (01.11a).
Side tables are read only for the clients in the frame (bureau_balance: for their
bureau records); per-client aggregates do not change, the label codes of previous
applications are those of these rows. Not carried over: input listing and prints,
processed_input_data.csv (181), the submission (251–253) and the importance plot
(255–261).

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
ROC AUC, predictions are labels at the training part's class share (20.10/5).

Data: the competition's training frame as check-data built it (E65) with the author's
side aggregates, cached as <data_dir>/frame.parquet on first load.
"""

import os
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "shep312/lightgbm-with-weighted-averages-dropout-787"
COMPETITION = "home-credit-default-risk"
TASK = "binary"
TARGET = "TARGET"
METRIC = "roc_auc"
MSS_COLUMNS = ("DAYS_BIRTH", "DAYS_ID_PUBLISH", "DAYS_EMPLOYED")  # 20.10/4
# The LightGBM settings live inside the wrapper; mpfi moves them by name (PPS).
MODEL_PARAMS = ("num_leaves", "min_data_in_leaf")
SPLIT_SEED = kaggle.SPLIT_SEED
KEY = "SK_ID_CURR"
LAST_APPLICATION_COLUMN = "AMT_REQ_CREDIT_BUREAU_YEAR"

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))

NON_OBJ_CATEGORICALS = [
    'FONDKAPREMONT_MODE', 'HOUR_APPR_PROCESS_START', 'HOUSETYPE_MODE',
    'NAME_EDUCATION_TYPE', 'NAME_FAMILY_STATUS', 'NAME_HOUSING_TYPE',
    'NAME_INCOME_TYPE', 'NAME_TYPE_SUITE', 'OCCUPATION_TYPE',
    'ORGANIZATION_TYPE', 'STATUS', 'NAME_CONTRACT_STATUS_CAVG',
    'WALLSMATERIAL_MODE', 'WEEKDAY_APPR_PROCESS_START', 'NAME_CONTRACT_TYPE_BAVG',
    'WEEKDAY_APPR_PROCESS_START_BAVG', 'NAME_CASH_LOAN_PURPOSE', 'NAME_CONTRACT_STATUS',
    'NAME_PAYMENT_TYPE', 'CODE_REJECT_REASON', 'NAME_TYPE_SUITE_BAVG',
    'NAME_CLIENT_TYPE', 'NAME_GOODS_CATEGORY', 'NAME_PORTFOLIO',
    'NAME_PRODUCT_TYPE', 'CHANNEL_TYPE', 'NAME_SELLER_INDUSTRY',
    'NAME_YIELD_GROUP', 'PRODUCT_COMBINATION', 'NAME_CONTRACT_STATUS_CCAVG'
]
LGBM_PARAMS = {
    'boosting': 'dart',
    'application': 'binary',
    'learning_rate': 0.1,
    'min_data_in_leaf': 30,
    'num_leaves': 31,
    'max_depth': -1,
    'feature_fraction': 0.5,
    'scale_pos_weight': 2,
    'drop_rate': 0.02
}
SIDE = ("bureau", "bureau_balance", "credit_card_balance", "POS_CASH_balance",
        "previous_application", "installments_payments")


def _as_object(df: pd.DataFrame) -> pd.DataFrame:
    return df.astype({c: object for c in df.columns if pd.api.types.is_string_dtype(df[c])})


def _read_for(path: Path, column: str, keys: set[int]) -> pd.DataFrame:
    parts = [
        chunk[chunk[column].isin(keys)]
        for chunk in pd.read_csv(path, chunksize=1_000_000, low_memory=False)
    ]
    return _as_object(pd.concat(parts, ignore_index=True))


def side_tables(folder: Path, clients: set[int]) -> dict[str, pd.DataFrame]:
    """The six side tables, restricted to the frame's clients (and their bureau records)."""
    tables = {stem: _read_for(folder / f"{stem}.csv", KEY, clients)
              for stem in SIDE if stem != "bureau_balance"}
    bureaus = set(tables["bureau"]["SK_ID_BUREAU"])
    tables["bureau_balance"] = _read_for(folder / "bureau_balance.csv", "SK_ID_BUREAU", bureaus)
    return tables


def _old_pandas_agg(right_df: pd.DataFrame, agg_method: str) -> pd.DataFrame:
    """groupby(SK_ID_CURR).agg(method) as pandas 0.23 returned it (see docstring)."""
    grouped = right_df.groupby('SK_ID_CURR')
    if agg_method == 'mean':
        return grouped.agg('mean', numeric_only=True)
    text = [c for c in right_df.columns if right_df[c].dtype == object and c != 'SK_ID_CURR']
    if not text:
        return grouped.agg(agg_method)
    counts, sizes = grouped[text].count(), grouped.size()
    mixed = [c for c in text if ((counts[c] > 0) & (counts[c] < sizes)).any()]
    return right_df.drop(columns=mixed).groupby('SK_ID_CURR').agg(agg_method)


def agg_and_merge(left_df: pd.DataFrame, right_df: pd.DataFrame, agg_method: str,
                  right_suffix: str) -> pd.DataFrame:
    agg_df = _old_pandas_agg(right_df, agg_method)
    merged_df = left_df.merge(agg_df, left_on='SK_ID_CURR', right_index=True, how='left',
                              suffixes=['', '_' + right_suffix + agg_method.upper()])
    return merged_df


def process_dataframe(input_df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    categorical_feats = input_df.columns[input_df.dtypes == 'object']
    for feat in categorical_feats:
        encoder = LabelEncoder()
        input_df[feat] = encoder.fit_transform(input_df[feat].fillna('NULL'))
    return input_df, categorical_feats.tolist()


def side_features(app_data: pd.DataFrame, bureau_df: pd.DataFrame, bureau_balance_df: pd.DataFrame,
                  credit_card_df: pd.DataFrame, pos_cash_df: pd.DataFrame,
                  prev_app_df: pd.DataFrame, install_df: pd.DataFrame) -> pd.DataFrame:
    """Lines 69–161 of feature_engineering; the ratio lines 58–67 are the features step."""
    prev_app_df = prev_app_df.copy()
    for column in ['DAYS_LAST_DUE', 'DAYS_TERMINATION', 'DAYS_FIRST_DRAWING', 'DAYS_FIRST_DUE',
                   'DAYS_LAST_DUE_1ST_VERSION']:
        prev_app_df[column] = prev_app_df[column].replace(365243, np.nan)

    agg_funs = {'SK_ID_CURR': 'count', 'AMT_CREDIT': 'sum'}
    prev_apps = prev_app_df.groupby('SK_ID_CURR').agg(agg_funs)
    prev_apps.columns = ['PREV APP COUNT', 'TOTAL PREV LOAN AMT']
    merged_df = app_data.merge(prev_apps, left_on='SK_ID_CURR', right_index=True, how='left')
    for agg_method in ['mean', 'max', 'min']:
        merged_df = agg_and_merge(merged_df, prev_app_df, agg_method, 'PRV')

    prev_app_df, cat_feats = process_dataframe(prev_app_df)
    prev_apps_cat_avg = prev_app_df[cat_feats + ['SK_ID_CURR']].groupby('SK_ID_CURR')\
                             .agg({k: lambda x: str(x.mode().iloc[0]) for k in cat_feats})
    merged_df = merged_df.merge(prev_apps_cat_avg, left_on='SK_ID_CURR', right_index=True,
                                how='left', suffixes=['', '_BAVG'])

    wm = lambda x: np.average(x, weights=-1/credit_card_df.loc[x.index, 'MONTHS_BALANCE'])  # noqa: E731
    numeric_cc = credit_card_df.loc[:, credit_card_df.dtypes != 'object']
    credit_card_avgs = numeric_cc.groupby('SK_ID_CURR').agg(wm)
    merged_df = merged_df.merge(credit_card_avgs, left_on='SK_ID_CURR', right_index=True,
                                how='left', suffixes=['', '_CC_WAVG'])
    for agg_method in ['mean', 'max', 'min']:
        merged_df = agg_and_merge(merged_df, credit_card_avgs, agg_method, 'CC')

    most_recent_index = credit_card_df.groupby('SK_ID_CURR')['MONTHS_BALANCE'].idxmax()
    cat_feats = credit_card_df.columns[credit_card_df.dtypes == 'object'].tolist() + ['SK_ID_CURR']
    merged_df = merged_df.merge(credit_card_df.loc[most_recent_index, cat_feats], left_on='SK_ID_CURR',
                                right_on='SK_ID_CURR', how='left', suffixes=['', '_CCAVG'])

    for agg_method in ['mean', 'max', 'min']:
        merged_df = agg_and_merge(merged_df, bureau_df, agg_method, 'B')

    most_recent_index = bureau_balance_df.groupby('SK_ID_BUREAU')['MONTHS_BALANCE'].idxmax()
    bureau_balance_df = bureau_balance_df.loc[most_recent_index, :]
    merged_df = merged_df.merge(bureau_balance_df, left_on='SK_ID_BUREAU', right_on='SK_ID_BUREAU',
                                how='left', suffixes=['', '_B_B'])

    wm = lambda x: np.average(x, weights=-1/pos_cash_df.loc[x.index, 'MONTHS_BALANCE'])  # noqa: E731
    f = {'CNT_INSTALMENT': wm, 'CNT_INSTALMENT_FUTURE': wm, 'SK_DPD': wm, 'SK_DPD_DEF': wm}
    cash_avg = pos_cash_df.groupby('SK_ID_CURR')[['CNT_INSTALMENT', 'CNT_INSTALMENT_FUTURE',
                                                  'SK_DPD', 'SK_DPD_DEF']].agg(f)
    merged_df = merged_df.merge(cash_avg, left_on='SK_ID_CURR', right_index=True,
                                how='left', suffixes=['', '_CAVG'])
    for agg_method in ['mean', 'max', 'min']:
        merged_df = agg_and_merge(merged_df, pos_cash_df, agg_method, 'PC')

    most_recent_index = pos_cash_df.groupby('SK_ID_CURR')['MONTHS_BALANCE'].idxmax()
    cat_feats = pos_cash_df.columns[pos_cash_df.dtypes == 'object'].tolist() + ['SK_ID_CURR']
    merged_df = merged_df.merge(pos_cash_df.loc[most_recent_index, cat_feats], left_on='SK_ID_CURR',
                                right_on='SK_ID_CURR', how='left', suffixes=['', '_CAVG'])

    for agg_method in ['mean', 'max', 'min']:
        merged_df = agg_and_merge(merged_df, install_df, agg_method, 'I')

    for table, suffix in [(bureau_df, '_CNT_BUREAU'), (credit_card_df, '_CNT_CRED_CARD'),
                          (pos_cash_df, '_CNT_POS_CASH'), (install_df, '_CNT_INSTALL')]:
        merged_df = merged_df.merge(pd.DataFrame(table['SK_ID_CURR'].value_counts()),
                                    left_on='SK_ID_CURR', right_index=True, how='left',
                                    suffixes=['', suffix])
    return merged_df


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    folder = Path(kaggle.frame_cli.DATA_DIR) / COMPETITION / "data"
    tables = side_tables(folder, set(frame[KEY]))
    frame = side_features(_as_object(frame), tables["bureau"], tables["bureau_balance"],
                          tables["credit_card_balance"], tables["POS_CASH_balance"],
                          tables["previous_application"], tables["installments_payments"])
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


class AuthorRatios(BaseEstimator, TransformerMixin):
    """Lines 58–67, inserted after the application columns; SK_ID_CURR dropped (184–186)."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorRatios":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        app = X.loc[:, :LAST_APPLICATION_COLUMN].copy()
        app['LOAN_INCOME_RATIO'] = app['AMT_CREDIT'] / app['AMT_INCOME_TOTAL']
        app['ANNUITY_INCOME_RATIO'] = app['AMT_ANNUITY'] / app['AMT_INCOME_TOTAL']
        app['ANNUITY LENGTH'] = app['AMT_CREDIT'] / app['AMT_ANNUITY']
        app['WORKING_LIFE_RATIO'] = app['DAYS_EMPLOYED'] / app['DAYS_BIRTH']
        app['INCOME_PER_FAM'] = app['AMT_INCOME_TOTAL'] / app['CNT_FAM_MEMBERS']
        app['CHILDREN_RATIO'] = app['CNT_CHILDREN'] / app['CNT_FAM_MEMBERS']
        rest = X.iloc[:, X.columns.get_loc(LAST_APPLICATION_COLUMN) + 1:]
        return pd.concat([app, rest], axis=1).drop(columns=[KEY], errors="ignore")


class LabelEncodeText(BaseEstimator, TransformerMixin):
    """process_dataframe (163–174) over the rows it is fitted on; NULL for gaps."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "LabelEncodeText":
        X = _as_object(X)
        self.text_ = X.columns[X.dtypes == 'object'].tolist()
        self.classes_ = {c: LabelEncoder().fit(X[c].fillna('NULL')).classes_ for c in self.text_}
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = _as_object(X).copy()
        for column, classes in self.classes_.items():
            out[column] = np.searchsorted(classes, out[column].fillna('NULL').to_numpy())
        return out


class DartCV(ClassifierMixin, BaseEstimator):
    """Lines 215–248: lgb.cv for the number of rounds, then lgb.train with it."""

    def __init__(self, num_leaves: int = 31, min_data_in_leaf: int = 30, nfold: int = 5,
                 num_boost_round: int = 600, early_stopping_rounds: int = 50,
                 categorical: tuple[str, ...] = tuple(NON_OBJ_CATEGORICALS),
                 random_state: int = 0) -> None:
        self.num_leaves = num_leaves
        self.min_data_in_leaf = min_data_in_leaf
        self.nfold = nfold
        self.num_boost_round = num_boost_round
        self.early_stopping_rounds = early_stopping_rounds
        self.categorical = categorical
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y: Any) -> "DartCV":
        self.classes_ = np.unique(y)
        params = {**LGBM_PARAMS, 'num_leaves': self.num_leaves,
                  'min_data_in_leaf': self.min_data_in_leaf,
                  'seed': self.random_state, 'num_threads': N_JOBS, 'verbose': -1}
        categorical = [c for c in dict.fromkeys(self.categorical) if c in X.columns]
        train_set = lgb.Dataset(data=X, label=np.asarray(y), categorical_feature=categorical,
                                free_raw_data=False)
        cv_results = lgb.cv(train_set=train_set, params=params, nfold=self.nfold,
                            num_boost_round=self.num_boost_round, metrics=['auc'],
                            seed=self.random_state,
                            callbacks=[lgb.early_stopping(self.early_stopping_rounds, verbose=False)])
        self.rounds_ = int(np.argmax(cv_results['valid auc-mean']))
        self.booster_ = lgb.train(train_set=train_set, params=params, num_boost_round=self.rounds_)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        positive = self.booster_.predict(X)
        return np.column_stack([1 - positive, positive])

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.classes_[(self.predict_proba(X)[:, 1] >= 0.5).astype(int)]


def build_pipeline() -> Pipeline:
    return Pipeline([("features", AuthorRatios()), ("encode", LabelEncodeText()),
                     ("model", DartCV())])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    train, held = frame.loc[~test], frame.loc[test]
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    prepare, model = pipeline[:-1], pipeline.steps[-1][1]
    features = prepare.fit_transform(pd.concat([train, held]).drop(columns=[TARGET]))
    if "encode" in pipeline.named_steps:
        text = pipeline.named_steps["encode"].text_
        model.set_params(categorical=tuple(text + NON_OBJ_CATEGORICALS))
    model.fit(features.iloc[:len(train)], train[TARGET].to_numpy())
    probabilities = model.predict_proba(features.iloc[len(train):])[:, 1]
    metric = roc_auc_score(held[TARGET], probabilities)
    labels = kaggle.labels_at_share(probabilities, float(train[TARGET].mean()))
    return RunResult(float(metric), held.index.to_numpy(), labels)
