"""CES adapter: Kaggle kernel sarboldipo/givemesomecredit-eda-logistic-regression-woe (E70, 03.11.2026).

GiveMeSomeCredit: whether a borrower will be seriously delinquent within two years. The
notebook's submitted model re-expressed as a scikit-learn Pipeline; the notebook is not
executed. Cell numbers are those of givemesomecredit-eda-logistic-regression-woe.ipynb.

The notebook's only submission is submission.csv (cell 216): the probabilities of the
random forest `rf` (cells 198, 208-210) on the ten original features. That forest is
carried over (21.10/1); the logistic regressions on raw and WOE dummies (cells 70-79,
158-167, 181-190, 206-207) write no file.

  fill  — gaps in MonthlyIncome and NumberOfDependents become 0, in training and test
          alike (cell 22).
  age   — age 0 becomes 18 (cell 49); the author does it on the training table only, so
          the step changes rows when fitting and passes the test rows unchanged.
  model — RandomForestClassifier(n_estimators 500, random_state 10, min_samples_leaf 5,
          max_depth 10, min_samples_split 3, n_jobs -1) (cell 198) fitted on all training
          rows, the ten features in the order of cs-training.csv (cells 68-69, 153, 208);
          the submission is predict_proba[:, 1] (cell 209). The settings are typed in by
          the author after his grid search of cell 196 and are kept as constants; the
          model seed replaces random_state 10.

The row id column ("Unnamed: 0") is the author's index (index_col=0, cell 4), not a feature.
Not carried over: EDA and plots (cells 5-63), the outlier rows found in cell 37 (their drop
in cell 38 is commented out), the WOE dummies and fine classing (cells 83-157, 177-180),
which only the logistic regressions use, the p-value regression (cells 170-175), the
forest comparison rf_func (cells 192-193), the grid searches (cell 196), cross-validation
and threshold tables (cells 199-204), feature importances (cells 211-214) and the
logistic-regression output lr_woe_model (cells 206-207), which is never written.

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
ROC AUC, predictions are labels at the training part's class share (20.10/5).
"""

from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "sarboldipo/givemesomecredit-eda-logistic-regression-woe"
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
AUTHOR_SEED = 10


class ZeroFill(BaseEstimator, TransformerMixin):
    """Cell 22: gaps in income and dependents become 0."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "ZeroFill":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = X.copy()
        for col in ("MonthlyIncome", "NumberOfDependents"):
            out[col] = out[col].fillna(0)
        return out


class TrainingAgeFloor(BaseEstimator, TransformerMixin):
    """Cell 49: age 0 becomes 18 in the training table; test rows are not touched."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "TrainingAgeFloor":
        return self

    def fit_transform(self, X: pd.DataFrame, y: Any = None, **fit_params: Any) -> pd.DataFrame:
        out = X.copy()
        out["age"] = out["age"].replace(0, 18)
        return out

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return X


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    return Pipeline([
        ("fill", ZeroFill()),
        ("age", TrainingAgeFloor()),
        ("model", RandomForestClassifier(n_estimators=500, random_state=AUTHOR_SEED, min_samples_leaf=5,
                                         max_depth=10, min_samples_split=3, n_jobs=-1)),
    ])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    pipeline = pipeline.set_params(model__random_state=model_seed)
    features = frame.drop(columns=[ID, TARGET])
    pipeline.fit(features.loc[~test], frame.loc[~test, TARGET])
    probabilities = pipeline.predict_proba(features.loc[test])[:, 1]
    metric = roc_auc_score(frame.loc[test, TARGET], probabilities)
    labels = kaggle.labels_at_share(probabilities, float(frame.loc[~test, TARGET].mean()))
    return RunResult(float(metric), frame.index[test].to_numpy(), labels)
