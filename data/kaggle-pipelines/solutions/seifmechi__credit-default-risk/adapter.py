"""CES adapter: Kaggle kernel seifmechi/credit-default-risk (E70, 05.11.2026).

home-credit-default-risk: whether a client will have payment difficulties. The notebook's
submitted model re-expressed as an imblearn Pipeline inside a random search; the notebook
is not executed. Cell numbers are those of credit-default-risk.ipynb.

  prep   — the author's preparation of application_train and application_test, kept as
           written, each table on its own (cells 14–15, 67–90): reduce_mem_usage picks
           int8/int16/int32 and float16/float32/float64 from the table's own min and max;
           SK_ID_CURR dropped; DAYS_EMPLOYED 365243 and CODE_GENDER 'XNA' set to NaN; the
           twenty FLAG_DOCUMENT columns summed and dropped; five AMT_REQ_CREDIT_BUREAU
           columns dropped; AGE, MEAN_EXT_SOURCE, YEARS_EMPLOYED, DAYS_BIRTH_SQUARED,
           DEBT_TO_INCOME_RATIO, INCOME_TO_CREDIT; the class columns of cell 77, where the
           test rows test AMT_GOODS_PRICE against 2000–7000 instead of the training rows'
           20000–70000 (an author slip, kept); _INCOME_CLASS and ANNUITY_CLASS are
           categoricals, which neither select_dtypes of cells 86 and 89 picks, so they never
           reach the model. Fitted on the training part: numeric columns with at least
           60 % gaps dropped (cell 84), the median imputer (cell 86). Text columns one-hot
           without a NaN column, each table on its own (cell 89); the training columns
           'NAME_INCOME_TYPE_Maternity leave' and 'NAME_FAMILY_STATUS_Unknown' dropped
           (cell 90).
  split  — train_test_split(stratify, test_size 0.25, random_state 27) of the prepared
           training table (cell 95); the model sees the 75 %, the rest fed only the
           author's printed scores.
  model  — RandomizedSearchCV (10 draws, RepeatedStratifiedKFold 4×1 random_state 1, ROC
           AUC, random_state 1) over an imblearn Pipeline MinMaxScaler → SMOTE(random_state
           1) → RFE(LogisticRegression(random_state 1, max_iter 1000)) → LogisticRegression
           (random_state 1), grid of cell 113; best_LR is the refitted best pipeline, and its
           predict_proba is the submission (cells 113–114, 135).

The submission (cell 135) is the logistic regression: the only model the notebook submits
(21.10/1). Behaviour on today's libraries (20.10/7), the same as the E71 check gives the
original: strings are object columns, as the author's pandas read them;
df[col].replace(..., inplace=True) of cell 67 works as in the author's pandas (under
pandas 3 Copy-on-Write it does nothing); the l1 draws fail inside the search with lbfgs and
score NaN, as in the author's scikit-learn.

Holdout (our data, 02.11 e): the holdout is one-hot encoded on its own as the author encodes
his test table, then given the training columns in their order, a missing one as 0 (the
fitted pipeline refuses other columns); a cell-90 column that the training part lacks is
not dropped.

Not carried over: EDA, tests and plots (cells 17–58, 75, 80), the simple estimators,
gradient boosting, XGBoost and random forest of cells 100–107, the gradient boosting search
(cells 117–118), evaluation plots and feature importance (cells 121–132): no submission
uses them.

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric ROC
AUC, predictions are labels at the training part's class share (20.10/5).

Data: the competition's training frame as check-data built it (E65), application_train
only, cached as <data_dir>/frame.parquet on first load.
"""

import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_selection import RFE
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import RandomizedSearchCV, RepeatedStratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "seifmechi/credit-default-risk"
COMPETITION = "home-credit-default-risk"
TASK = "binary"
TARGET = "TARGET"
METRIC = "roc_auc"
MSS_COLUMNS = ("DAYS_BIRTH", "DAYS_ID_PUBLISH", "DAYS_EMPLOYED")  # 20.10/4
SPLIT_SEED = kaggle.SPLIT_SEED
AUTHOR_SPLIT_SEED = 27
SEARCH_SEED = 1
FOLD_SEED = 1

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))

FLAG_DOCUMENT = [f"FLAG_DOCUMENT_{i}" for i in range(2, 22)]
AMT_REQ_CREDIT = ['AMT_REQ_CREDIT_BUREAU_HOUR', 'AMT_REQ_CREDIT_BUREAU_DAY',
                  'AMT_REQ_CREDIT_BUREAU_WEEK', 'AMT_REQ_CREDIT_BUREAU_MON', 'AMT_REQ_CREDIT_BUREAU_QRT']
TRAIN_DROP = ['NAME_INCOME_TYPE_Maternity leave', 'NAME_FAMILY_STATUS_Unknown']
PARAM_GRID = {
    'r__n_features_to_select': [40, 50, 70],
    'r__step': [3, 4, 5],
    's__sampling_strategy': ['auto', 0.5, 1.0],
    'm__penalty': ['l1', 'l2'],
    'm__C': [0.001, 0.01, 0.1],
    'm__max_iter': [200, 300],
}


def reduce_mem_usage(df: pd.DataFrame) -> pd.DataFrame:
    for col in df.columns:
        col_type = df[col].dtype
        if col_type != object:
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
    return df


def _author_table(table: pd.DataFrame, training: bool) -> pd.DataFrame:
    """Cells 14–15 and 67–77 on one table; `training` picks the goods-price bounds of cell 77."""
    df = table.astype({c: object for c in table.columns if pd.api.types.is_string_dtype(table[c])})
    df = reduce_mem_usage(df.reset_index(drop=True))
    df = df.drop('SK_ID_CURR', axis=1)
    df['DAYS_EMPLOYED'] = df['DAYS_EMPLOYED'].replace(365243, np.nan)
    df['CODE_GENDER'] = df['CODE_GENDER'].replace('XNA', np.nan)
    df['FLAG_DOCUMENT'] = df[FLAG_DOCUMENT].sum(axis=1)
    df = df.drop(FLAG_DOCUMENT, axis=1)
    df = df.drop(AMT_REQ_CREDIT, axis=1)
    df['AGE'] = df['DAYS_BIRTH'] / (-365)
    df['MEAN_EXT_SOURCE'] = df[['EXT_SOURCE_1', 'EXT_SOURCE_2', 'EXT_SOURCE_3']].mean(axis=1)
    df['YEARS_EMPLOYED'] = df['DAYS_EMPLOYED'] / (-365)
    df['DAYS_BIRTH_SQUARED'] = df['DAYS_BIRTH'] ** 2
    df['DEBT_TO_INCOME_RATIO'] = df['AMT_CREDIT'] / df['AMT_INCOME_TOTAL']
    df['INCOME_TO_CREDIT'] = df['AMT_INCOME_TOTAL'] / df['AMT_CREDIT']
    low, high = (20000, 70000) if training else (2000, 7000)
    df['_INCOME_CLASS'] = pd.qcut(df['AMT_INCOME_TOTAL'], 3, labels=['Low_INCOME', 'Medium_INCOME', 'High_INCOME'])
    df['ANNUITY_CLASS'] = pd.qcut(df['AMT_ANNUITY'], 3, labels=['Low_ANNUITY', 'Medium_ANNUITY', 'High_ANNUITY'])
    df['AMT_GOODS_PRICE_0.2_0.7'] = np.where((df['AMT_GOODS_PRICE'] <= high) & (df['AMT_GOODS_PRICE'] >= low), 1, 0)
    df['DAYS_BIRTH_CLASS'] = np.where(df['DAYS_BIRTH'] < -15000, 1, 0)
    df['CREDIT_UNDER_100K'] = np.where(df['AMT_CREDIT'] < 100000, 1, 0)
    df['YEARS_EMPLOYED_CLASS'] = np.where(df['DAYS_EMPLOYED'] < 100000, 1, 0)
    return df


def _matrix(df: pd.DataFrame, imputer: SimpleImputer) -> pd.DataFrame:
    """Cells 86 and 89: imputed numeric columns, then one-hot text columns without NaN."""
    numeric = df.select_dtypes(include='number')
    dummies = pd.get_dummies(df.select_dtypes(include='object'), dummy_na=False)
    return pd.concat([pd.DataFrame(imputer.transform(numeric), columns=numeric.columns), dummies], axis=1)


class AuthorPrep(BaseEstimator, TransformerMixin):
    """Cells 14–90. fit_transform is the training table's path, transform the test table's."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorPrep":
        self.fit_transform(X, y)
        return self

    def fit_transform(self, X: pd.DataFrame, y: Any = None, **fit_params: Any) -> pd.DataFrame:
        df = _author_table(X, training=True)
        numeric = df.select_dtypes(include=['number'])
        # Cell 84 runs on application_train with its TARGET; TARGET has no gaps, so the list is the same.
        self.highly_missing_ = numeric.loc[:, numeric.isna().mean() >= 0.6].columns
        df = df.drop(self.highly_missing_, axis=1).drop(columns=[TARGET], errors='ignore')
        self.imputer_ = SimpleImputer(strategy='median').fit(df.select_dtypes(include='number'))
        matrix = _matrix(df, self.imputer_)
        matrix = matrix.drop([c for c in TRAIN_DROP if c in matrix.columns], axis=1)
        self.columns_ = matrix.columns
        return matrix

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = _author_table(X, training=False).drop(self.highly_missing_, axis=1)
        return _matrix(df, self.imputer_).reindex(columns=self.columns_, fill_value=0)


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    inner = ImbPipeline([
        ('scaler', MinMaxScaler()),
        ('s', SMOTE(random_state=1)),
        ('r', RFE(estimator=LogisticRegression(random_state=1, max_iter=1000))),
        ('m', LogisticRegression(random_state=1)),
    ])
    search = RandomizedSearchCV(
        estimator=inner, param_distributions=PARAM_GRID, n_iter=10, scoring='roc_auc',
        cv=RepeatedStratifiedKFold(n_splits=4, n_repeats=1, random_state=FOLD_SEED),
        verbose=0, n_jobs=N_JOBS, random_state=SEARCH_SEED,
    )
    return Pipeline([("prep", AuthorPrep()), ("model", search)])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    # The estimators' seeds take the run's seed; the author's fold and draw seeds stay fixed.
    seeded = {k: model_seed for k in pipeline.get_params()
              if k.endswith("random_state") and k != "model__random_state"}
    pipeline = pipeline.set_params(**seeded)
    prep, model = pipeline.named_steps["prep"], pipeline.named_steps["model"]
    train = frame.loc[~test].reset_index(drop=True)
    X = prep.fit_transform(train)
    target = train[TARGET]
    X_train, _, y_train, _ = train_test_split(X, target, stratify=target, test_size=0.25,
                                              random_state=AUTHOR_SPLIT_SEED)
    model.fit(X_train, y_train)
    held = prep.transform(frame.loc[test].drop(columns=[TARGET]))
    probabilities = model.predict_proba(held)[:, 1]
    metric = roc_auc_score(frame.loc[test, TARGET], probabilities)
    labels = kaggle.labels_at_share(probabilities, float(frame.loc[~test, TARGET].mean()))
    return RunResult(float(metric), frame.index[test].to_numpy(), labels)
