"""CES adapter: Kaggle kernel billptw/give-me-some-credit-fp (E70, 05.11.2026).

GiveMeSomeCredit: whether a borrower will be seriously delinquent within two years. The
notebook's final XGBoost model (cell 53), whose probabilities are the submission
(cell 61), re-expressed as a scikit-learn Pipeline; the notebook is not executed. Cell
numbers are those of give-me-some-credit-fp.ipynb.

  impute — SimpleImputer(strategy='median') (cell 42, get_pipeline).
  scale  — PowerTransformer() with its defaults, Yeo-Johnson and standardisation
           (cell 42).
  model  — XGBClassifier(max_depth 4, learning_rate 0.01, n_estimators 800,
           subsample 0.5, scale_pos_weight 20) (cell 53); the author sets no seed, so
           xgboost's default seed 0 is replaced by the run's seed (at seed 0 it is the
           author's), and n_jobs -1 by CES_N_JOBS.

Training follows the author: the row number "Unnamed: 0" is dropped (cell 7), and the
model is fitted on 70 % of the rows, train_test_split(test_size 0.3, random_state 42)
(cell 40); the other 30 % only feed his printed scores (cells 51, 53). The test
features are the columns after the row number and the target (cell 61,
test_df.iloc[:, 2:]).

Not carried over: EDA, tables and plots (cells 12–36), the cross-validation of five
baseline models (cell 45) and the randomized search of XGBoost hyperparameters (cell
48), whose results the notebook prints but never uses — the final hyperparameters are
typed into cell 53 —, the printed evaluation and ROC curve (cells 51, 53), feature
importances and SHAP (cells 56, 58), and the submission file (cell 61).

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
ROC AUC, predictions are labels at the training part's class share (20.10/5).
"""

import os
from pathlib import Path

import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PowerTransformer
from xgboost import XGBClassifier

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "billptw/give-me-some-credit-fp"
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
AUTHOR_SPLIT_SEED = 42

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    model = XGBClassifier(max_depth=4, learning_rate=0.01, n_estimators=800, subsample=0.5,
                          scale_pos_weight=20, n_jobs=N_JOBS, random_state=0)
    return Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", PowerTransformer()),
                     ("clf", model)])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    train = frame.loc[~test].drop(columns=[ID])
    X, y = train.drop(columns=[TARGET]), train[TARGET]
    X_train, _, y_train, _ = train_test_split(X, y, test_size=0.3, random_state=AUTHOR_SPLIT_SEED)
    pipeline.fit(X_train, y_train)
    held = frame.loc[test].drop(columns=[ID, TARGET])
    probabilities = pipeline.predict_proba(held)[:, 1]
    metric = roc_auc_score(frame.loc[test, TARGET], probabilities)
    labels = kaggle.labels_at_share(probabilities, float(frame.loc[~test, TARGET].mean()))
    return RunResult(float(metric), frame.index[test].to_numpy(), labels)
