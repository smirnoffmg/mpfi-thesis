"""CES adapter: Kaggle kernel caesarlupum/modeling-give-me-some-credit (E70, 01.11.2026).

GiveMeSomeCredit: whether a borrower will be seriously delinquent within two years. The
notebook tries a logistic regression, a random forest and XGBoost on an 80/20 split of
the training table, grid-searches the XGBoost tree count and submits a second XGBoost
with 120 trees set by hand (cells 41, 49–51). That model is re-expressed as a
scikit-learn Pipeline; the notebook is not executed. Cell numbers are those of
modeling-give-me-some-credit.ipynb.

  rows  — training rows only: rows with a gap dropped (`train.dropna()`, cell 15), the
          row number "Unnamed: 0" dropped (cell 15), then the author's split
          train_test_split(test_size 0.2, random_state 2020), not stratified (cell 28);
          the model sees the 80 % part, the other 20 % only feed his printed AUC (cells
          29, 42). Done in `run`, before the model. The test rows keep their gaps
          (cells 49–50), which XGBoost routes by its default direction.
  model — XGBClassifier(n_estimators 120, n_jobs -1) with the library's other defaults
          (cell 41), on the ten features in the table's order. The author gives it no
          seed; here it gets the run's model seed. With no row or column subsampling the
          seed changes nothing.

Not carried over: EDA, plots and the plotting helpers (cells 2, 8, 13–14, 17–19, 22–23,
25, 27, 30, 33, 36, 43, 45, 47, 56), the feature importance by ExtraTreesRegressor on
log1p of the target (cells 21–22; only plotted), the logistic regressions, the forest and
the first XGBoost with 220 trees with their printed AUC (cells 26, 28–29, 31–32, 34–35),
the grid search over n_estimators (cells 39–40; its best value is not used, 120 is set
by hand), the submission file and the saved model (cells 50–51, 57), and the version
print (cell 54).

Library defaults are today's (20.10/7): the author's xgboost of 2020 may have had other
defaults for depth and learning rate; the E71 check runs the original in this
environment.

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
ROC AUC, predictions are labels at the training part's class share (20.10/5).
"""

import os
from pathlib import Path

import pandas as pd
import xgboost as xgb
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "caesarlupum/modeling-give-me-some-credit"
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
AUTHOR_SPLIT_SEED = 2020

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
    return Pipeline([("model", xgb.XGBClassifier(n_estimators=120, n_jobs=N_JOBS, random_state=0))])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    # Cells 15 and 28: gaps and the row number dropped, then the author's own 80/20 split.
    train = frame.loc[~test].dropna().drop(columns=[ID])
    x_train, _, y_train, _ = train_test_split(train.drop(columns=[TARGET]), train[TARGET].astype("uint8"),
                                              test_size=0.2, random_state=AUTHOR_SPLIT_SEED)
    pipeline.fit(x_train, y_train)
    held = frame.loc[test].drop(columns=[ID, TARGET])
    probabilities = pipeline.predict_proba(held)[:, 1]
    metric = roc_auc_score(frame.loc[test, TARGET], probabilities)
    labels = kaggle.labels_at_share(probabilities, float(frame.loc[~test, TARGET].mean()))
    return RunResult(float(metric), frame.index[test].to_numpy(), labels)
