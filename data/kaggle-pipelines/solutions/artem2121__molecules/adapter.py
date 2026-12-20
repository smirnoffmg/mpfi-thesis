"""CES adapter: Kaggle kernel artem2121/molecules (E70, 20.10.2026).

bioresponse: whether a molecule elicits a biological response. The notebook compares
grid, random, hyperopt and Optuna searches for a logistic regression and a random
forest; its submission (cells 44–45) comes from the last of them, the logistic
regression tuned by Optuna (cells 40–43). That model is re-expressed here; the notebook
is not executed. Cell numbers are those of molecules.ipynb.

  model — LogisticRegression(random_state 42) on the raw descriptors, its penalty (l2
          or none), solver (lbfgs or sag) and C (0.01 to 1 in steps of 0.198) chosen by
          an Optuna study of 20 trials that maximises F1 on the training rows
          themselves (cells 40–41), then refitted on them (cell 43).

The author gives the study no sampler seed, so his own runs differ; here the run's model
seed seeds the TPE sampler. Today's scikit-learn takes None for no penalty where the
author wrote 'none'; the study still chooses between the labels 'l2' and 'none', so
its draws are unchanged (20.10/7).

Not carried over: the earlier searches and models (cells 11–36), whose results the
submission does not use.

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
ROC AUC, predictions are labels at the training part's class share (20.10/5).
"""

from pathlib import Path
from typing import Any

import numpy as np
import optuna
import pandas as pd
from sklearn import linear_model, metrics
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "artem2121/molecules"
COMPETITION = "bioresponse"
TASK = "binary"
TARGET = "Activity"
METRIC = "roc_auc"
MSS_COLUMNS = ("D27", "D15", "D19")  # 20.10/4
SPLIT_SEED = kaggle.SPLIT_SEED

AUTHOR_SEED = 42
N_TRIALS = 20


def _logistic(penalty: str, solver: str, C: float) -> linear_model.LogisticRegression:
    return linear_model.LogisticRegression(penalty=None if penalty == 'none' else penalty, solver=solver, C=C,
                                           random_state=AUTHOR_SEED)


class OptunaLogistic(ClassifierMixin, BaseEstimator):
    """Cells 40–43: the study on the training rows, then the best parameters refitted."""

    def __init__(self, random_state: int = 0) -> None:
        self.random_state = random_state

    def fit(self, X: Any, y: Any) -> "OptunaLogistic":
        def optuna_lr(trial: optuna.Trial) -> float:
            penalty = trial.suggest_categorical('penalty', ['l2', 'none'])
            solver = trial.suggest_categorical('solver', ['lbfgs', 'sag'])
            C = trial.suggest_float('C', 0.01, 1, step=0.198)
            model = _logistic(penalty, solver, C)
            model.fit(X, y)
            return float(metrics.f1_score(y, model.predict(X)))

        optuna.logging.set_verbosity(optuna.logging.WARNING)
        study = optuna.create_study(study_name="LogisticRegression", direction="maximize",
                                    sampler=optuna.samplers.TPESampler(seed=self.random_state))
        study.optimize(optuna_lr, n_trials=N_TRIALS)
        self.best_params_ = study.best_params
        self.model_ = _logistic(**study.best_params).fit(X, y)
        self.classes_ = self.model_.classes_
        return self

    def predict_proba(self, X: Any) -> np.ndarray:
        return self.model_.predict_proba(X)


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    return Pipeline([("model", OptunaLogistic())])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    features = frame.drop(columns=[TARGET])
    pipeline.fit(features.loc[~test], frame.loc[~test, TARGET])
    probabilities = pipeline.predict_proba(features.loc[test])[:, 1]
    metric = roc_auc_score(frame.loc[test, TARGET], probabilities)
    labels = kaggle.labels_at_share(probabilities, float(frame.loc[~test, TARGET].mean()))
    return RunResult(float(metric), frame.index[test].to_numpy(), labels)
