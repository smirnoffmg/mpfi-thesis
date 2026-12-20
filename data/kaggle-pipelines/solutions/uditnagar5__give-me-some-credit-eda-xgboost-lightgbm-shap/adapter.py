"""CES adapter: Kaggle kernel uditnagar5/give-me-some-credit-eda-xgboost-lightgbm-shap (E70, 01.11.2026).

GiveMeSomeCredit: whether a borrower will be seriously delinquent within two years. The
notebook tunes a LightGBM and an XGBoost by random search, fixes the best settings of
each by hand and submits the LightGBM, which it names as chosen (cells 115–116). That
model is re-expressed as a scikit-learn Pipeline; the notebook is not executed. Cell
numbers are those of give-me-some-credit-eda-xgboost-lightgbm-shap.ipynb.

  rows     — training rows only, before the pipeline (cells 44, 50): rows with DebtRatio
             above its 95 % quantile whose MonthlyIncome equals their target are dropped,
             then rows with RevolvingUtilizationOfUnsecuredLines above 13. The first
             filter reads the target; the holdout is not filtered, as the author's test
             file is not.
  features — the author's feature code, kept as written (cells 29, 34, 54, 60, 68–78):
             the 96/98 codes of the three past-due counts capped at 13, 11, 17 on the
             training rows and at 19, 9, 18 on the test rows (constants the author read
             off each file); gaps in MonthlyIncome take the training median, in
             NumberOfDependents 0; seven new features (income per person, monthly debt,
             isRetired, revolving lines and two flags, income in thousands); every column
             whose skew over training and test rows together exceeds 0.5 in absolute
             value goes through boxcox1p with λ 0.15. Like the author's train/test
             concatenation (cell 68), it is fitted on every row at once: the training part
             first, the holdout after (`first_part` rows).
  model    — LGBMClassifier(objective binary, max_depth 5, num_leaves 50, colsample_bytree
             0.4, subsample 0.9, min_child_weight 6, min_data_in_leaf 600, min_split_gain
             0.25, scale_pos_weight 10, 900 trees, importance_type gain, random_state 2020;
             cell 89), the settings the author copied from his search, fitted on 70 % of the
             training rows, train_test_split(test_size 0.3, random_state 2020) (cell 84); the
             other 30 % only feed his printed scores. subsample without subsample_freq draws
             no bags, as in the author's LightGBM; colsample_bytree makes the seed matter.

The run's model seed goes to the LightGBM (at 2020 it is the author's); the author's
split seed 2020 is kept. The row number "Unnamed: 0" is dropped as the author drops it
(cell 20).

Not carried over: EDA, prints and plots (cells 3–14, 22–27, 30, 32, 36–42, 46–48, 52, 56,
58, 62–65, 72, 74, 80), the LightGBM search (cells 86–87; its best settings are typed in
by hand in cell 89), the printed scores, ROC curve, importances and SHAP of the LightGBM
(cells 90–99), the XGBoost search and model (cells 101–114), which no submission uses,
and the submission file (cells 116–118).

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
ROC AUC, predictions are labels at the training part's class share (20.10/5).
"""

import os
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy import special, stats
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "uditnagar5/give-me-some-credit-eda-xgboost-lightgbm-shap"
COMPETITION = "GiveMeSomeCredit"
TASK = "binary"
TARGET = "SeriousDlqin2yrs"
METRIC = "roc_auc"
MSS_COLUMNS = (  # 20.10/4
    "RevolvingUtilizationOfUnsecuredLines",
    "NumberOfTimes90DaysLate",
    "NumberOfTime30-59DaysPastDueNotWorse",
)
SPLIT_SEED = kaggle.SPLIT_SEED
ID = "Unnamed: 0"
AUTHOR_SEED = 2020

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))
PAST_DUE = ("NumberOfTime30-59DaysPastDueNotWorse", "NumberOfTime60-89DaysPastDueNotWorse",
            "NumberOfTimes90DaysLate")
TRAIN_CAPS = (13, 11, 17)
TEST_CAPS = (19, 9, 18)


def _author_rows(train: pd.DataFrame) -> pd.DataFrame:
    """Cells 44 and 50: outliers dropped from the training rows."""
    high_debt = train["DebtRatio"] > train["DebtRatio"].quantile(0.95)
    train = train[~(high_debt & (train[TARGET] == train["MonthlyIncome"]))]
    return train[train["RevolvingUtilizationOfUnsecuredLines"] <= 13]


def _cap(part: pd.DataFrame, caps: tuple[int, ...]) -> pd.DataFrame:
    part = part.copy()
    for column, cap in zip(PAST_DUE, caps):
        part.loc[part[column] >= 90, column] = cap
    return part


def _skewed(df: pd.DataFrame) -> pd.Index:
    """Cell 76: columns whose absolute skew exceeds 0.5."""
    columns = df.dtypes[df.dtypes != "object"].index
    skew = df[columns].apply(lambda x: stats.skew(x.dropna())).sort_values(ascending=False)
    skew = pd.DataFrame({"skew": skew})
    return skew[abs(skew) > 0.5].dropna().index


class AuthorFeatures(BaseEstimator, TransformerMixin):
    """Cells 29–78 over every row; the parts are treated apart where the author does."""

    def __init__(self, first_part: int = 0, boxcox_lambda: float = 0.15) -> None:
        self.first_part = first_part
        self.boxcox_lambda = boxcox_lambda

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorFeatures":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        cut = self.first_part or len(X)
        train, test = _cap(X.iloc[:cut], TRAIN_CAPS), _cap(X.iloc[cut:], TEST_CAPS)
        train["MonthlyIncome"] = train["MonthlyIncome"].fillna(train["MonthlyIncome"].median())
        train["NumberOfDependents"] = train["NumberOfDependents"].fillna(0)
        test["MonthlyIncome"] = test["MonthlyIncome"].fillna(train["MonthlyIncome"].median())
        test["NumberOfDependents"] = test["NumberOfDependents"].fillna(0)
        df = pd.concat([train, test])
        df["MonthlyIncomePerPerson"] = (df["MonthlyIncome"] / (df["NumberOfDependents"] + 1)).fillna(0)
        debt = df["MonthlyIncome"] * df["DebtRatio"]
        debt = debt.where(debt.notna(), df["DebtRatio"])
        df["MonthlyDebt"] = np.where(debt == 0, df["DebtRatio"], debt)
        df["isRetired"] = np.where((df["age"] > 65), 1, 0)
        df["RevolvingLines"] = df["NumberOfOpenCreditLinesAndLoans"] - df["NumberRealEstateLoansOrLines"]
        df["hasRevolvingLines"] = np.where((df["RevolvingLines"] > 0), 1, 0)
        df["hasMultipleRealEstates"] = np.where((df["NumberRealEstateLoansOrLines"] >= 2), 1, 0)
        df["incomeDivByThousand"] = df["MonthlyIncome"] / 1000
        for column in _skewed(df):
            df[column] = special.boxcox1p(df[column], self.boxcox_lambda)
        return df


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    model = lgb.LGBMClassifier(colsample_bytree=0.4, importance_type="gain", max_depth=5,
                               min_child_weight=6, min_data_in_leaf=600, min_split_gain=0.25,
                               n_estimators=900, num_leaves=50, objective="binary",
                               random_state=AUTHOR_SEED, scale_pos_weight=10, subsample=0.9,
                               n_jobs=N_JOBS, verbose=-1)
    return Pipeline([("features", AuthorFeatures()), ("model", model)])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    train = _author_rows(frame.loc[~test].drop(columns=[ID]))
    held = frame.loc[test].drop(columns=[ID, TARGET])
    if "features" in pipeline.named_steps:
        pipeline.set_params(features__first_part=len(train))
    prepare, model = pipeline[:-1], pipeline.steps[-1][1]
    features = prepare.fit_transform(pd.concat([train.drop(columns=[TARGET]), held]))
    fit_rows, held_rows = features.iloc[:len(train)], features.iloc[len(train):]
    x_train, _, y_train, _ = train_test_split(fit_rows.to_numpy(), train[TARGET].to_numpy(), test_size=0.3,
                                              random_state=AUTHOR_SEED)
    model.fit(x_train, y_train.flatten(), feature_name=fit_rows.columns.to_list())
    probabilities = model.predict_proba(held_rows)[:, 1]
    metric = roc_auc_score(frame.loc[test, TARGET], probabilities)
    labels = kaggle.labels_at_share(probabilities, float(frame.loc[~test, TARGET].mean()))
    return RunResult(float(metric), frame.index[test].to_numpy(), labels)
