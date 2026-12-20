"""CES adapter: Kaggle kernel arezoodahesh/home-credit-default-risk-part02-boosting-models (E70, 04.11.2026).

home-credit-default-risk: whether a client will have payment difficulties. The
notebook's model re-expressed as a scikit-learn Pipeline; the notebook is not executed.
Cell numbers are those of home-credit-default-risk-part02-boosting-models.ipynb.

  prepare — the author's preprocessing, kept as written (cells 6, 19–72). The training
            part and the holdout (the author's test) are processed apart, each by its
            own statistics where the author does so, and joined where he joins them:
            columns with less than 60 % filled values dropped, per part by its own count
            (cells 19–22); float columns filled with the part's own mean (cells 28–38);
            numeric columns of the test that have values outside the training part's
            Q1 − 1.5·IQR … Q3 + 1.5·IQR (cell 42, `outlier_test`) clipped to those bounds
            in both parts (cells 45, 48; the replace via 9999999/1111111 is the author's);
            text columns filled with the part's own mode (cell 59), ORGANIZATION_TYPE
            dropped (cells 62, 67), every text column coded by a LabelEncoder fitted on
            each part apart (cell 63, so a category missing from the holdout shifts the
            holdout's codes); MinMaxScaler fitted on the training part over the
            author's typed list of 70 columns, every feature but SK_ID_CURR (cell 72).
            SK_ID_CURR stays a feature, as in the notebook. Fitted on every row at once:
            the training part first, the holdout after (`first_part` rows).
  model   — LGBMClassifier(reg_lambda 0.1, reg_alpha 0.2, num_leaves 70, 250 trees,
            min_child_samples 800, learning_rate 0.05, max_bin 500, objective binary,
            class_weight balanced, random_state 100) fitted on the training part, its
            predict_proba on the test is the submission (cells 77, 89–91). The notebook
            names it the best model (cell 88) and submits it alone (21.10/1).

Not carried over: listing of input files (cell 2), data views, EDA and plots (cells
8–15, 33, 57, 87), the printed outlier counts (41, 44, 46, 47, 49), the cross-validation
prints of cells 77, 81, 84 (they score copies, the fitted model is cell 89), XGBoost and
AdaBoost (cells 79–84, 86: fitted for the ROC plot, not submitted), the commented random
searches (cells 76, 80, 83), the submission file (cell 91).

The author's hyperparameters are typed in after a random search (cell 76, commented
out) on the full Kaggle train. random_state goes to LightGBM's seed; without bagging or
feature subsampling it changes nothing. n_jobs is CES_N_JOBS (the author's −1), verbose
−1 silences LightGBM's log only. Text columns are cast to object, as the author's pandas
read them, so the dtype selections of cells 23 and 52 pick what they picked.

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
ROC AUC, predictions are labels at the training part's class share (20.10/5).

Data: the competition's training frame as check-data built it (E65), cached as
<data_dir>/frame.parquet on first load.
"""

import os
from pathlib import Path
from typing import Any

import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, MinMaxScaler

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "arezoodahesh/home-credit-default-risk-part02-boosting-models"
COMPETITION = "home-credit-default-risk"
TASK = "binary"
TARGET = "TARGET"
METRIC = "roc_auc"
MSS_COLUMNS = ("DAYS_BIRTH", "DAYS_ID_PUBLISH", "DAYS_EMPLOYED")  # 20.10/4
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))

# cell 72
COL = ['NAME_CONTRACT_TYPE', 'CODE_GENDER', 'FLAG_OWN_CAR',
       'FLAG_OWN_REALTY', 'CNT_CHILDREN', 'AMT_INCOME_TOTAL', 'AMT_CREDIT',
       'AMT_ANNUITY', 'AMT_GOODS_PRICE', 'NAME_TYPE_SUITE', 'NAME_INCOME_TYPE',
       'NAME_EDUCATION_TYPE', 'NAME_FAMILY_STATUS', 'NAME_HOUSING_TYPE',
       'REGION_POPULATION_RELATIVE', 'DAYS_BIRTH', 'DAYS_EMPLOYED',
       'DAYS_REGISTRATION', 'DAYS_ID_PUBLISH', 'FLAG_MOBIL', 'FLAG_EMP_PHONE',
       'FLAG_WORK_PHONE', 'FLAG_CONT_MOBILE', 'FLAG_PHONE', 'FLAG_EMAIL',
       'OCCUPATION_TYPE', 'CNT_FAM_MEMBERS', 'REGION_RATING_CLIENT',
       'REGION_RATING_CLIENT_W_CITY', 'WEEKDAY_APPR_PROCESS_START',
       'HOUR_APPR_PROCESS_START', 'REG_REGION_NOT_LIVE_REGION',
       'REG_REGION_NOT_WORK_REGION', 'LIVE_REGION_NOT_WORK_REGION',
       'REG_CITY_NOT_LIVE_CITY', 'REG_CITY_NOT_WORK_CITY',
       'LIVE_CITY_NOT_WORK_CITY', 'EXT_SOURCE_2', 'EXT_SOURCE_3',
       'OBS_30_CNT_SOCIAL_CIRCLE', 'DEF_30_CNT_SOCIAL_CIRCLE',
       'OBS_60_CNT_SOCIAL_CIRCLE', 'DEF_60_CNT_SOCIAL_CIRCLE',
       'DAYS_LAST_PHONE_CHANGE', 'FLAG_DOCUMENT_2', 'FLAG_DOCUMENT_3',
       'FLAG_DOCUMENT_4', 'FLAG_DOCUMENT_5', 'FLAG_DOCUMENT_6',
       'FLAG_DOCUMENT_7', 'FLAG_DOCUMENT_8', 'FLAG_DOCUMENT_9',
       'FLAG_DOCUMENT_10', 'FLAG_DOCUMENT_11', 'FLAG_DOCUMENT_12',
       'FLAG_DOCUMENT_13', 'FLAG_DOCUMENT_14', 'FLAG_DOCUMENT_15',
       'FLAG_DOCUMENT_16', 'FLAG_DOCUMENT_17', 'FLAG_DOCUMENT_18',
       'FLAG_DOCUMENT_19', 'FLAG_DOCUMENT_20', 'FLAG_DOCUMENT_21',
       'AMT_REQ_CREDIT_BUREAU_HOUR', 'AMT_REQ_CREDIT_BUREAU_DAY',
       'AMT_REQ_CREDIT_BUREAU_WEEK', 'AMT_REQ_CREDIT_BUREAU_MON',
       'AMT_REQ_CREDIT_BUREAU_QRT', 'AMT_REQ_CREDIT_BUREAU_YEAR']


def outlier_detect(df: pd.DataFrame, col: str, Q1: pd.Series, Q3: pd.Series, IQR: pd.Series) -> pd.DataFrame:
    q1_col = Q1[col]
    iqr_col = IQR[col]
    q3_col = Q3[col]
    return df[((df[col] < (q1_col - 1.5 * iqr_col)) | (df[col] > (q3_col + 1.5 * iqr_col)))]


def replace_upper(df: pd.DataFrame, col: str, Q1: pd.Series, Q3: pd.Series, IQR: pd.Series) -> None:
    iqr_col = IQR[col]
    q3_col = Q3[col]
    tmp = 9999999
    upper = q3_col + 1.5 * iqr_col
    df[col] = df[col].where(lambda x: (x < (upper)), tmp)
    df[col] = df[col].replace(tmp, upper)


def replace_lower(df: pd.DataFrame, col: str, Q1: pd.Series, Q3: pd.Series, IQR: pd.Series) -> None:
    q1_col = Q1[col]
    iqr_col = IQR[col]
    tmp = 1111111
    lower = q1_col - 1.5 * iqr_col
    df[col] = df[col].where(lambda x: (x > (lower)), tmp)
    df[col] = df[col].replace(tmp, lower)


def replace_mode(df: pd.DataFrame, col: str) -> None:
    df[col] = df[col].fillna(df[col].mode()[0])


def replace_mean(df: pd.DataFrame, col: str) -> None:
    df[col] = df[col].fillna(df[col].mean())


class AuthorPrepare(BaseEstimator, TransformerMixin):
    """Cells 19–72 over every row given: the training part first, the holdout after."""

    def __init__(self, first_part: int = 0) -> None:
        self.first_part = first_part

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorPrepare":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        if not 0 < self.first_part < len(X):
            raise ValueError("AuthorPrepare needs the training part and the holdout together")
        X = X.astype({c: object for c in X.columns if pd.api.types.is_string_dtype(X[c])})
        train = X.iloc[:self.first_part].reset_index(drop=True)
        test = X.iloc[self.first_part:].reset_index(drop=True)

        train_new = train.dropna(axis=1, thresh=len(train) * 0.60)
        test_new = test.dropna(axis=1, thresh=len(test) * 0.60)

        numeric = train_new[train_new.columns[train_new.dtypes != object].tolist()]
        numeric_test = test_new[test_new.columns[test_new.dtypes != object].tolist()]
        final_numeric_feature_test = numeric_test.columns.tolist()

        continuous = numeric[numeric.columns[numeric.dtypes == float].tolist()]
        continuous_test = numeric_test[numeric_test.columns[numeric_test.dtypes == float].tolist()]
        continuous_col = continuous.columns

        Q1 = train_new.quantile(0.25, numeric_only=True)
        Q3 = train_new.quantile(0.75, numeric_only=True)
        IQR = Q3 - Q1

        for col in continuous.columns[continuous.isnull().sum() != 0].tolist():
            replace_mean(continuous, col)
        for col in continuous_test.columns[continuous_test.isnull().sum() != 0].tolist():
            replace_mean(continuous_test, col)
        numeric[continuous_col] = continuous[continuous_col]
        numeric_test[continuous_col] = continuous_test[continuous_col]

        outlier_test = [
            col for col in final_numeric_feature_test
            if outlier_detect(numeric_test[final_numeric_feature_test], col, Q1, Q3, IQR).shape[0] != 0
        ]
        for col in outlier_test:
            replace_upper(numeric, col, Q1, Q3, IQR)
        for col in outlier_test:
            replace_upper(numeric_test, col, Q1, Q3, IQR)
        for col in outlier_test:
            replace_lower(numeric, col, Q1, Q3, IQR)
        for col in outlier_test:
            replace_lower(numeric_test, col, Q1, Q3, IQR)

        categorical = train_new[train_new.columns[train_new.dtypes == object].tolist()]
        categorical_test = test_new[test_new.columns[test_new.dtypes == object].tolist()]
        for col in categorical.columns:
            replace_mode(categorical, col)
        for col in categorical_test.columns:
            replace_mode(categorical_test, col)
        categorical = categorical.drop(['ORGANIZATION_TYPE'], axis=1)
        categorical_test = categorical_test.drop(['ORGANIZATION_TYPE'], axis=1)
        le = LabelEncoder()
        categorical = categorical.apply(lambda c: le.fit_transform(c))
        categorical_test = categorical_test.apply(lambda c: le.fit_transform(c))

        col_names_cat = categorical.columns
        col_names = numeric_test.columns
        train_new[col_names_cat] = categorical[col_names_cat]
        train_new[col_names] = numeric[col_names]
        test_new[col_names] = numeric_test[col_names]
        test_new[col_names_cat] = categorical_test[col_names_cat]
        train_new = train_new.drop(['ORGANIZATION_TYPE'], axis=1)
        test_new = test_new.drop(['ORGANIZATION_TYPE'], axis=1)

        x_train = train_new
        scaler = MinMaxScaler()
        x_train[COL] = pd.DataFrame(scaler.fit_transform(x_train[COL]))
        test_new[COL] = pd.DataFrame(scaler.transform(test_new[COL]))
        return pd.concat([x_train, test_new], ignore_index=True)


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    model = LGBMClassifier(**{'reg_lambda': 0.1,
                              'reg_alpha': 0.2,
                              'num_leaves': 70,
                              'n_estimators': 250,
                              'min_child_samples': 800,
                              'learning_rate': 0.05,
                              'max_bin': 500,
                              'objective': 'binary',
                              'n_jobs': N_JOBS,
                              'class_weight': 'balanced',
                              'random_state': 100,
                              'verbose': -1})
    return Pipeline([("prepare", AuthorPrepare()), ("model", model)])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    train, held = frame.loc[~test], frame.loc[test]
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    if "prepare" in pipeline.named_steps:
        pipeline.set_params(prepare__first_part=len(train))
    prepare, model = pipeline[:-1], pipeline.steps[-1][1]
    features = prepare.fit_transform(pd.concat([train, held]).drop(columns=[TARGET]))
    model.fit(features.iloc[:len(train)], train[TARGET].to_numpy())
    probabilities = model.predict_proba(features.iloc[len(train):])[:, 1]
    metric = roc_auc_score(held[TARGET], probabilities)
    labels = kaggle.labels_at_share(probabilities, float(train[TARGET].mean()))
    return RunResult(float(metric), held.index.to_numpy(), labels)
