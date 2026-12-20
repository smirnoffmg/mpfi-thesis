"""CES adapter: Kaggle kernel reboot2h/credit-scoring (E70, 04.11.2026).

GiveMeSomeCredit: whether a borrower will be seriously delinquent within two years. The
notebook fits a baseline XGBoost, tunes a second one by hyperopt, tries two gap fills
and writes one submission, of the tuned model (cell 17); that model is re-expressed as a
scikit-learn Pipeline; the notebook is not executed. Cell numbers are those of
credit-scoring.ipynb.

  split — train_test_split(test_size 0.2, random_state 42, stratified by the target)
          of the training table (cell 8); the tuned model sees only the 80 % part, the
          other 20 % feed the baseline's early stopping alone.
  model — hyperopt TPE, 20 evaluations (cell 14), over n_estimators 10–4000 step 10,
          learning_rate U(0.00001, 0.03), max_depth 3–7, subsample and colsample_bytree
          U(0.60, 0.95), reg_lambda U(1, 20) (cell 13); each scored by the mean ROC AUC
          of an XGBClassifier over StratifiedKFold(5) without shuffling on the 80 % part
          (cell 13); the best draw, as int() for the counts, is fitted on that part and
          predicts probabilities (cell 16). Gaps stay gaps: xgboost handles them.

The author seeds neither hyperopt (fmin without rstate draws from a fresh generator) nor
the boosters (xgboost's default seed 0); here the run's model seed goes to fmin's rstate
(01.11 a) and to every XGBClassifier (library default seed replaced by the run seed).
The author's row number (the first, unnamed column, read as the index) is not a feature.
The author's cross-validation runs on all cores (n_jobs=-1); here, as in the original
of the E71 check, it runs CES_N_JOBS folds at a time with one booster thread each.

Not carried over: EDA and plots (cells 4–7), the baseline XGBoost with early stopping on
the 20 % part (cells 9–10) and the two gap-fill experiments (cells 20–30): their
submissions are commented out (cells 11, 24, 30) and the author keeps neither (cell 31).

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
ROC AUC, predictions are labels at the training part's class share (20.10/5).
"""

import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from hyperopt import fmin, hp, tpe
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "reboot2h/credit-scoring"
COMPETITION = "GiveMeSomeCredit"
TASK = "binary"
TARGET = "SeriousDlqin2yrs"
METRIC = "roc_auc"
MSS_COLUMNS = (  # 20.10/4
    "RevolvingUtilizationOfUnsecuredLines",
    "NumberOfTimes90DaysLate",
    "NumberOfTime30-59DaysPastDueNotWorse",
)
# The boosters are built inside the search, out of reach; mpfi moves the search size (PPS).
MODEL_PARAMS = ("max_evals",)
SPLIT_SEED = kaggle.SPLIT_SEED
ID = "Unnamed: 0"
AUTHOR_SPLIT_SEED = 42

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))

SPACE = {
    'n_estimators': hp.quniform('n_estimators', 10, 4000, 10),
    'learning_rate': hp.uniform('learning_rate', 0.00001, 0.03),
    'max_depth': hp.quniform('max_depth', 3, 7, 1),
    'subsample': hp.uniform('subsample', 0.60, 0.95),
    'colsample_bytree': hp.uniform('colsample_bytree', 0.60, 0.95),
    'reg_lambda': hp.uniform('reg_lambda', 1, 20),
}


class HyperoptXGB(ClassifierMixin, BaseEstimator):
    """Cells 13–16: TPE search of an XGBClassifier by 5-fold ROC AUC, the best one refitted."""

    def __init__(self, max_evals: int = 20, random_state: int = 0) -> None:
        self.max_evals = max_evals
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y: Any) -> "HyperoptXGB":
        def objective(params: dict[str, Any]) -> float:
            params = {'n_estimators': int(params['n_estimators']),
                      'learning_rate': params['learning_rate'],
                      'max_depth': int(params['max_depth']),
                      'subsample': params['subsample'],
                      'colsample_bytree': params['colsample_bytree'],
                      'reg_lambda': params['reg_lambda'],
                      }
            booster = XGBClassifier(**params, random_state=self.random_state, n_jobs=1)
            cv = StratifiedKFold(5)
            score = cross_val_score(booster, X, y, scoring='roc_auc', cv=cv, n_jobs=N_JOBS).mean()
            return -score

        best = fmin(fn=objective, space=SPACE, max_evals=self.max_evals, algo=tpe.suggest,
                    rstate=np.random.default_rng(self.random_state), show_progressbar=False)
        self.best_ = best
        self.model_ = XGBClassifier(n_estimators=int(best['n_estimators']),
                                    colsample_bytree=best['colsample_bytree'],
                                    learning_rate=best['learning_rate'],
                                    max_depth=int(best['max_depth']),
                                    subsample=best['subsample'],
                                    reg_lambda=best['reg_lambda'],
                                    random_state=self.random_state, n_jobs=N_JOBS)
        self.model_.fit(X, y)
        self.classes_ = self.model_.classes_
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return self.model_.predict_proba(X)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.model_.predict(X)


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    return Pipeline([("model", HyperoptXGB())])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    train = frame.loc[~test].drop(columns=[ID])
    X, y = train.drop(columns=[TARGET]), train[TARGET]
    X_train, _, y_train, _ = train_test_split(X, y, test_size=0.2, random_state=AUTHOR_SPLIT_SEED, stratify=y)
    pipeline.fit(X_train, y_train)
    held = frame.loc[test].drop(columns=[ID, TARGET])
    probabilities = pipeline.predict_proba(held)[:, 1]
    metric = roc_auc_score(frame.loc[test, TARGET], probabilities)
    labels = kaggle.labels_at_share(probabilities, float(frame.loc[~test, TARGET].mean()))
    return RunResult(float(metric), frame.index[test].to_numpy(), labels)
