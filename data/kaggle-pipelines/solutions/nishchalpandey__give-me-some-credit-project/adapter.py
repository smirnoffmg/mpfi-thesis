"""CES adapter: Kaggle kernel nishchalpandey/give-me-some-credit-project (E70, 04.11.2026).

GiveMeSomeCredit: whether a borrower will be seriously delinquent within two years. The
notebook fits a logistic regression, a random forest and an XGBoost on the same column
transformer and submits only the XGBoost (cell 51); that model is re-expressed as a
scikit-learn Pipeline; the notebook is not executed. Cell numbers are those of
give-me-some-credit-project.ipynb.

  prep  — the author's preprocess() (cell 19), applied to whatever table it is given, as
          he applies it to train and test apart (cell 20): age groups by pd.cut at
          0/25/35/45/55/70; MonthlyIncome 0 → gap, gaps filled with the median income of
          the row's age group, the medians taken before the zeros become gaps; the four
          columns RevolvingUtilizationOfUnsecuredLines, DebtRatio, MonthlyIncome and
          NumberRealEstateLoansOrLines clipped at Q1 − 1.5 IQR and Q3 + 1.5 IQR of the
          same table; the three past-due counts cut to 0 / 1–4 / 5+; NumberOfDependents
          to 0 if zero else 1 (a gap is not zero, so it becomes 1 and the mode fill after
          it finds nothing — kept); log1p of NumberOfOpenCreditLinesAndLoans; age and the
          three counts dropped. The row number "Unnamed: 0" stays in the table, as in the
          author's X (cell 23), and reaches the model through remainder="passthrough".
  col   — make_column_transformer: OneHotEncoder(handle_unknown="ignore") on
          NumberRealEstateLoansOrLines, NumberOfDependents, age_group and the three cut
          counts, StandardScaler on the other four columns, the rest passed through
          (cells 22, 25).
  model — XGBClassifier(binary:logistic, logloss, 200 trees, depth 4, eta 0.1,
          scale_pos_weight = negatives / positives of the rows it is fitted on,
          random_state 45) (cells 45–46), fitted on 80 % of the preprocessed training
          rows, train_test_split(test_size 0.2, random_state 45) (cell 24); the other
          20 % only feed his printed precision, recall and F1.

The author's split seed 45 stays fixed; the run's model seed goes to the XGBoost's
random_state (45 at the author's seed). use_label_encoder=False is not passed: xgboost
3 no longer has the parameter and only warns that it is unused.

Not carried over: EDA, summaries and plots (cells 0, 6–17), the Data Dictionary and
sample entry reads (cell 2, unused), the logistic regressions and the random forest with
their threshold tables (cells 25–44; the shared column transformer is refitted by the
XGBoost pipeline), the printed scores (cells 48–49) and the submission file (cell 51).

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
ROC AUC, predictions are labels at the training part's class share (20.10/5).
"""

import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import make_column_transformer
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "nishchalpandey/give-me-some-credit-project"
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
AUTHOR_SPLIT_SEED = 45

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))

CAT = ['NumberRealEstateLoansOrLines', 'NumberOfDependents', 'age_group', '30-59_Due', '60-89_Due', '90+_Due']
NUM = ['RevolvingUtilizationOfUnsecuredLines', 'DebtRatio', 'MonthlyIncome', 'NumberOfOpenCreditLinesAndLoans']
OUTLIERS = ['RevolvingUtilizationOfUnsecuredLines', 'DebtRatio', 'MonthlyIncome', 'NumberRealEstateLoansOrLines']


def _cut_count(x: Any) -> int:
    return 0 if x == 0 else 1 if x < 5 else 2


def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    """Cell 19, line for line; every statistic is of the table given."""
    df = df.copy()
    bins = [0, 25, 35, 45, 55, 70, float('inf')]
    df['age_group'] = pd.cut(df['age'], bins=bins, labels=[0, 1, 2, 3, 4, 5], include_lowest=True)
    median_income_by_age = df.groupby('age_group', observed=False)['MonthlyIncome'].median()
    df['MonthlyIncome'] = df['MonthlyIncome'].replace(0, np.nan)
    df['MonthlyIncome'] = df.apply(lambda row: median_income_by_age[row['age_group']] if pd.isnull(row['MonthlyIncome'])
                                   else row['MonthlyIncome'], axis=1)
    for col in OUTLIERS:
        q1, q3 = df[col].quantile(0.25), df[col].quantile(0.75)
        iqr = q3 - q1
        df[col] = df[col].clip(lower=q1 - 1.5 * iqr, upper=q3 + 1.5 * iqr)
    df['30-59_Due'] = df['NumberOfTime30-59DaysPastDueNotWorse'].apply(_cut_count)
    df['60-89_Due'] = df['NumberOfTime60-89DaysPastDueNotWorse'].apply(_cut_count)
    df['90+_Due'] = df['NumberOfTimes90DaysLate'].apply(_cut_count)
    df['NumberOfDependents'] = df['NumberOfDependents'].apply(lambda x: 0 if x == 0 else 1)
    df['NumberOfDependents'] = df['NumberOfDependents'].fillna(value=df['NumberOfDependents'].mode()[0])
    df['NumberOfOpenCreditLinesAndLoans'] = np.log1p(df['NumberOfOpenCreditLinesAndLoans'])
    return df.drop(['NumberOfTime30-59DaysPastDueNotWorse', 'NumberOfTime60-89DaysPastDueNotWorse',
                    'NumberOfTimes90DaysLate', 'age'], axis=1)


class OwnPreprocess(BaseEstimator, TransformerMixin):
    """Cells 19–20: the statistics are those of the very table being transformed."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "OwnPreprocess":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return preprocess(X)


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    col = make_column_transformer((OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT),
                                  (StandardScaler(), NUM), remainder='passthrough')
    model = XGBClassifier(objective='binary:logistic', eval_metric='logloss', n_estimators=200, max_depth=4,
                          learning_rate=0.1, random_state=45, n_jobs=N_JOBS)
    return Pipeline([("prep", OwnPreprocess()), ("col", col), ("model", model)])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    # The author preprocesses the whole training table, then splits 80/20 (cells 20, 23–24).
    prep, rest = pipeline.steps[0][1], pipeline[1:]
    train = frame.loc[~test]
    X = prep.fit_transform(train.drop(columns=[TARGET]))
    x_train, _, y_train, _ = train_test_split(X, train[TARGET], test_size=0.2, random_state=AUTHOR_SPLIT_SEED)
    rest.set_params(model__scale_pos_weight=(y_train == 0).sum() / (y_train == 1).sum())  # cell 45
    rest.fit(x_train, y_train)
    held = prep.transform(frame.loc[test].drop(columns=[TARGET]))
    probabilities = rest.predict_proba(held)[:, 1]
    metric = roc_auc_score(frame.loc[test, TARGET], probabilities)
    labels = kaggle.labels_at_share(probabilities, float(train[TARGET].mean()))
    return RunResult(float(metric), frame.index[test].to_numpy(), labels)
