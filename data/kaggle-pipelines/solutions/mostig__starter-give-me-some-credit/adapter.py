"""CES adapter: Kaggle kernel mostig/starter-give-me-some-credit (E70, 01.11.2026).

GiveMeSomeCredit: whether a borrower will be seriously delinquent within two years. The
notebook's LightGBM re-expressed as a scikit-learn Pipeline; the notebook is not
executed. Cell numbers are those of starter-give-me-some-credit.ipynb.

  fill  — gaps in NumberOfDependents take 0 (cell 80); gaps in MonthlyIncome take the
          rounded prediction of a RandomForestRegressor(200 trees, max_depth 3,
          random_state 2021) fitted on the rows of the same table that have an income,
          on every other feature (cells 81–82: `iloc[:, 2:]` without ID and target).
          The author fills the training and the test table apart, each with a forest of
          its own rows, and so does this step: the training part when training, the
          holdout when predicting. No target enters the forest.
  model — LGBMClassifier(is_unbalance, max_depth 14, num_leaves 30, max_bin 40,
          learning_rate 0.025, n_estimators 180, feature_fraction 0.6) (cell 114), the
          model of the only submission (cells 118–119).

Training follows the author: after the fill, training rows with age 0 (cell 84),
RevolvingUtilizationOfUnsecuredLines ≥ 13 (cell 85), NumberOfTimes90DaysLate > 17
(cell 86) and DebtRatio above its 97.5 % quantile (cell 87) are dropped, then duplicate
rows (cell 91; the row number "Unnamed: 0", renamed ID in cell 77, is among the columns,
so nothing is a duplicate — kept as written); 90 % of the rows,
train_test_split(test_size 0.1, random_state 2021, stratified, cell 95), train the
model, the other 10 % only feed the author's printed AUC (cell 115). The filters read
features only, never the target.

Seeds: the author seeds the income forest (2021) and his split (2021) but not the
LightGBM; the run's model seed goes to the forest and to the LightGBM (decision 01.11 a),
the split keeps 2021. At model seed 2021 the forest is the author's.

Not carried over: EDA, outlier counting and plots (cells 7–74), the forest and the
default LightGBM of cells 98 and 100 and the one-at-a-time tuning loops of cells
102–113, none of which feeds the submission (cell 114 types the settings in by hand).

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
ROC AUC, predictions are labels at the training part's class share (20.10/5).
"""

import os
from pathlib import Path
from typing import Any

import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "mostig/starter-give-me-some-credit"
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
AUTHOR_SPLIT_SEED = 2021

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))


class OwnForestFill(BaseEstimator, TransformerMixin):
    """Cells 80–82: dependents gaps to 0, income gaps from a forest fitted on the same table."""

    def __init__(self, random_state: int = AUTHOR_SPLIT_SEED) -> None:
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y: Any = None) -> "OwnForestFill":
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = X.copy()
        out["NumberOfDependents"] = out["NumberOfDependents"].fillna(0)
        known = out[out.MonthlyIncome.notnull()]
        unknown = out[out.MonthlyIncome.isnull()]
        if len(unknown):
            rfr = RandomForestRegressor(random_state=self.random_state, n_estimators=200, max_depth=3,
                                        n_jobs=N_JOBS)
            rfr.fit(known.drop("MonthlyIncome", axis=1), known["MonthlyIncome"])
            predicted = rfr.predict(unknown.drop("MonthlyIncome", axis=1)).round(0)
            out.loc[out.MonthlyIncome.isnull(), "MonthlyIncome"] = predicted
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
    model = LGBMClassifier(is_unbalance=True, max_depth=14, num_leaves=30, max_bin=40, learning_rate=0.025,
                           n_estimators=180, feature_fraction=0.6, random_state=0, n_jobs=N_JOBS,
                           verbose=-1)
    return Pipeline([("fill", OwnForestFill()), ("model", model)])


def _author_rows(train: pd.DataFrame) -> pd.DataFrame:
    """Cells 84–91: the training rows the author keeps."""
    train = train[train["age"] > 0]
    train = train[train["RevolvingUtilizationOfUnsecuredLines"] < 13]
    train = train[train["NumberOfTimes90DaysLate"] <= 17]
    train = train.loc[train["DebtRatio"] <= train["DebtRatio"].quantile(0.975)]
    return train.drop_duplicates()


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    prepare, model = pipeline[:-1], pipeline.steps[-1][1]
    # The author fills the whole training table, then drops rows, then splits 90/10 (cells 80–95).
    train = frame.loc[~test]
    features = prepare.fit_transform(train.drop(columns=[ID, TARGET]))
    kept = _author_rows(pd.concat([train[[ID, TARGET]], features], axis=1))
    train_X, _, train_y, _ = train_test_split(
        kept.drop(columns=[ID, TARGET]), kept[TARGET].astype("uint8"), test_size=.1,
        random_state=AUTHOR_SPLIT_SEED, stratify=kept[TARGET].astype("uint8"),
    )
    model.fit(train_X, train_y)
    held = prepare.transform(frame.loc[test].drop(columns=[ID, TARGET]))
    probabilities = model.predict_proba(held)[:, 1]
    metric = roc_auc_score(frame.loc[test, TARGET], probabilities)
    labels = kaggle.labels_at_share(probabilities, float(frame.loc[~test, TARGET].mean()))
    return RunResult(float(metric), frame.index[test].to_numpy(), labels)
