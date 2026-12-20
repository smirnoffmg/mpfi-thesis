"""CES adapter: Kaggle kernel jagadeesh06/give-me-some-credit-eda-imputation-rf-xgb (E70, 26.10.2026).

GiveMeSomeCredit: whether a borrower will be seriously delinquent within two years. The
notebook tunes a random forest and an XGBoost by random search and writes two
submissions, both of the forest: one trained on the rows as they are (cell 53) and one
on SMOTE-oversampled rows (cell 68), naming neither as chosen; the last one is carried
over (21.10/1). That model is re-expressed as an imblearn Pipeline; the notebook is not
executed. Cell numbers are those of give-me-some-credit-eda-imputation-rf-xgb.ipynb.

  fill  — gaps in MonthlyIncome take the column's mean, gaps in NumberOfDependents its
          mode (cells 23–26); the author fills whatever table he has, the training rows
          before his split and the test rows when predicting, and so does this step.
  smote — SMOTE(random_state 0) over the author's 80 % training rows,
          train_test_split(test_size 0.2, random_state 116214) on the filled table
          (cells 40, 60); the other 20 % only feed his printed accuracy.
  model — RandomizedSearchCV of a RandomForestClassifier() with the library defaults
          over n_estimators, max_depth and min_samples_leaf (10 draws, 5-fold CV,
          accuracy), refitted on the oversampled rows; its best forest predicts
          (cells 42–44, 61–62, 66).

The author seeds neither the search nor the forest, so his own runs differ; here the
run's model seed is given to both and to SMOTE (at seed 0 SMOTE is the author's). The
row number "Unnamed: 0" is dropped as the author drops it (cells 11–15, 35–36).

Not carried over: EDA and plots (cells 7–33, 50, 65), the first search on the rows
without oversampling and its submission (cells 45–53), the XGBoost search (cells
54–58), whose model no submission uses, and the printed scores (cells 47, 58, 63).

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
ROC AUC, predictions are labels at the training part's class share (20.10/5).
"""

import os
from pathlib import Path
from typing import Any

import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import RandomizedSearchCV, train_test_split

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "jagadeesh06/give-me-some-credit-eda-imputation-rf-xgb"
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
AUTHOR_SPLIT_SEED = 116214

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))
PARAM_GRID = {
    "n_estimators": [9, 18, 27, 36, 100, 150],
    "max_depth": [2, 3, 5, 7, 9],
    "min_samples_leaf": [2, 4, 6, 8],
}


class OwnFill(BaseEstimator, TransformerMixin):
    """Cells 23–26: gaps take the mean and the mode of the very table being filled."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "OwnFill":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = X.copy()
        out["MonthlyIncome"] = out["MonthlyIncome"].fillna(out["MonthlyIncome"].mean())
        out["NumberOfDependents"] = out["NumberOfDependents"].fillna(out["NumberOfDependents"].mode()[0])
        return out


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    search = RandomizedSearchCV(RandomForestClassifier(random_state=0), param_distributions=PARAM_GRID, cv=5,
                                random_state=0, n_jobs=N_JOBS)
    return Pipeline([("fill", OwnFill()), ("smote", SMOTE(random_state=0)), ("model", search)])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    steps = [step for _, step in pipeline.steps[:-1]]
    model = pipeline.steps[-1][1]
    # The author fills the whole training table, then splits 80/20, then oversamples (cells 23–24, 40, 60).
    before = [s for s in steps if not hasattr(s, "fit_resample")]
    samplers = [s for s in steps if hasattr(s, "fit_resample")]

    def through(X: pd.DataFrame, fit: bool = False) -> pd.DataFrame:
        for step in before:
            X = step.fit_transform(X) if fit else step.transform(X)
        return X

    train = frame.loc[~test].drop(columns=[ID])
    X = through(train.drop(columns=[TARGET]), fit=True)
    # Arrays as in cell 40 (X.values): on a DataFrame imblearn casts the synthetic rows back
    # to the integer dtypes of the count columns, which the author's SMOTE does not.
    x_train, _, y_train, _ = train_test_split(X.to_numpy(), train[TARGET].to_numpy(), test_size=0.2,
                                              random_state=AUTHOR_SPLIT_SEED)
    for sampler in samplers:
        x_train, y_train = sampler.fit_resample(x_train, y_train)
    model.fit(x_train, y_train)
    held = through(frame.loc[test].drop(columns=[ID, TARGET])).to_numpy()
    probabilities = model.predict_proba(held)[:, 1]
    metric = roc_auc_score(frame.loc[test, TARGET], probabilities)
    labels = kaggle.labels_at_share(probabilities, float(frame.loc[~test, TARGET].mean()))
    return RunResult(float(metric), frame.index[test].to_numpy(), labels)
