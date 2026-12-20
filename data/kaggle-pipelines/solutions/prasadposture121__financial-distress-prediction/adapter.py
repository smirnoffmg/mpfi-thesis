"""CES adapter: Kaggle kernel prasadposture121/financial-distress-prediction (E70, 05.11.2026).

GiveMeSomeCredit: whether a borrower will be seriously delinquent within two years. The
notebook writes two submissions, a decision tree (submission.csv, cells 122–126) and a
random forest (submission1.csv, cells 176–180); the last one, the forest, is carried over
(21.10/1; the author also calls it the better one in cell 181). It is re-expressed as a
scikit-learn Pipeline; the notebook is not executed. Cell numbers are those of
financial-distress-prediction.ipynb.

  sample — every positive row and a sample of frac 0.06684 of the negative rows of the
           training table (cell 21); the author leaves the sample unseeded, here it takes
           the run's model seed (01.11 a).
  clip   — each of the ten features clipped to mean ± 2 std of the very table being
           clipped (cells 26–31): the limits of the sampled training rows for them, the
           limits of the test rows for the test rows. All ten limits are taken before any
           column is clipped, as the author computes them in cells 27–28.
  impute — SimpleImputer(median), fitted on the clipped training table (cells 44–45).
  scale  — MinMaxScaler, fitted on the same table (cells 50–51); the author fits it on the
           table before imputing, whose minimum and maximum are the same, since a median
           lies between them.
  model  — RandomForestClassifier(800 trees, max_depth 12, max_leaf_nodes 89,
           max_features 5, min_samples_split 11, min_samples_leaf 1, random_state 42;
           cell 176), fitted on 75 % of the table, train_test_split(test_size 0.25)
           unseeded by the author and seeded here with the run's model seed (cell 58,
           01.11 a). The other 25 % only feed his printed accuracies.

The author submits predict() labels (cells 177–180) to a ROC AUC competition; the adapter
returns the forest's probabilities, scored as probabilities (05.11 x). The forest fits on
CES_N_JOBS threads (the author's n_jobs=-1) and predicts on one.

Not carried over: EDA and plots (cells 11–19, 24, 33, 35, 38, 46–47, 52–55, 78, 85, 144),
the decision tree, its tuning and its submission (cells 60–126), the untuned forest and
the refit of its trees (cells 130–140), the tuning loops of the forest (cells 146–173),
whose printed choices the author typed into cell 176 (04.11 j), and the saved model
(cells 183–187); none of them feeds the forest's submission.

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
ROC AUC, predictions are labels at the training part's class share (20.10/5).
"""

import os
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "prasadposture121/financial-distress-prediction"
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
NEGATIVE_FRACTION = 0.06684

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))
INPUT_COLS = ['RevolvingUtilizationOfUnsecuredLines', 'age',
              'NumberOfTime30-59DaysPastDueNotWorse', 'DebtRatio', 'MonthlyIncome',
              'NumberOfOpenCreditLinesAndLoans', 'NumberOfTimes90DaysLate',
              'NumberRealEstateLoansOrLines', 'NumberOfTime60-89DaysPastDueNotWorse',
              'NumberOfDependents']


class OwnClip(BaseEstimator, TransformerMixin):
    """Cells 26–31: every column clipped to mean ± 2 std of the very table being clipped."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "OwnClip":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = X[INPUT_COLS].astype(float)
        limits = {c: (out[c].mean() - 2 * out[c].std(), out[c].mean() + 2 * out[c].std()) for c in INPUT_COLS}
        for column, (lower, upper) in limits.items():
            out.loc[out[column] < lower, column] = lower
            out.loc[out[column] > upper, column] = upper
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
    forest = RandomForestClassifier(random_state=42, n_jobs=N_JOBS, n_estimators=800, max_depth=12,
                                    max_leaf_nodes=89, max_features=5, min_samples_split=11,
                                    min_samples_leaf=1, min_impurity_decrease=0.0)
    return Pipeline([("clip", OwnClip()), ("impute", SimpleImputer(strategy='median')),
                     ("scale", MinMaxScaler()), ("model", forest)])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    prepare, model = pipeline[:-1], pipeline.steps[-1][1]
    train = frame.loc[~test]
    negative = train[train[TARGET] == 0].sample(frac=NEGATIVE_FRACTION, random_state=model_seed)
    train = pd.concat([negative, train[train[TARGET] == 1]], axis=0)
    inputs = prepare.fit_transform(train.drop(columns=[TARGET]))
    x_train, _, y_train, _ = train_test_split(inputs, train[TARGET].to_numpy(), test_size=0.25,
                                              random_state=model_seed)
    model.fit(x_train, y_train)
    probabilities = model.predict_proba(prepare.transform(frame.loc[test].drop(columns=[TARGET])))[:, 1]
    metric = roc_auc_score(frame.loc[test, TARGET], probabilities)
    labels = kaggle.labels_at_share(probabilities, float(frame.loc[~test, TARGET].mean()))
    return RunResult(float(metric), frame.index[test].to_numpy(), labels)
