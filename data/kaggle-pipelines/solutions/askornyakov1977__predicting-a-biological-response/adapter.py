"""CES adapter: Kaggle kernel askornyakov1977/predicting-a-biological-response (E70, 31.10.2026).

bioresponse: whether a molecule elicits a biological response. The notebook compares
grid, random, hyperopt and Optuna searches for a logistic regression and then for a
random forest; its one submission (cells 105–110) comes from `model` as cell 98 leaves
it — the random forest with the parameters of the last Optuna study (cells 95–98). That
model is re-expressed here; the notebook is not executed. Cell numbers are those of
predicting-a-biological-response.ipynb.

  data  — every descriptor as is, Activity the target (cell 20).
  split — train_test_split(stratify, test_size 0.2, random_state 42) of the training
          rows (cell 22); the model sees only the 80 % part, the 20 % is the author's
          validation for printouts and is not used further.
  model — RandomForestClassifier(random_state 42) with n_estimators (110–300 by 10),
          min_samples_leaf (7–15), max_depth (5–11) and criterion (entropy, gini)
          chosen by an Optuna study of 50 trials with TPESampler(seed 42) that maximises
          the mean F1 of 5-fold cross_val_score on the 80 % part (cells 95–96; a failed
          trial scores 0, as the author's try/except), then refitted with the best
          parameters on the 80 % part (cell 98).

The author's split keeps his seed 42; the run's model seed replaces his seed in the TPE
sampler and in the forests. Cross-validation runs on CES_N_JOBS processes where the
author asks for all cores; the forests are seeded, so this changes no score.

Not carried over: the exploration (cells 9–16: info, head, class shares, countplot);
the logistic regression and its searches (cells 25–63) and the forest's earlier searches
(cells 67–90), whose results the submission does not use; the printouts of cells 97–98
on the author's validation part; the submission file (cells 102–110). The submission is
`predict_proba`, so the probabilities are the score here as well.

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
ROC AUC, predictions are labels at the training part's class share (20.10/5).
"""

import os
from pathlib import Path
from typing import Any

import numpy as np
import optuna
import pandas as pd
from sklearn import ensemble, model_selection
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "askornyakov1977/predicting-a-biological-response"
COMPETITION = "bioresponse"
TASK = "binary"
TARGET = "Activity"
METRIC = "roc_auc"
MSS_COLUMNS = ("D27", "D15", "D19")  # 20.10/4
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))
AUTHOR_SEED = 42
N_TRIALS = 50


class OptunaForest(ClassifierMixin, BaseEstimator):
    """Cells 22, 95–98: the author's 80 % part, the study on it, the best forest refitted."""

    def __init__(self, split_seed: int = AUTHOR_SEED, random_state: int = AUTHOR_SEED) -> None:
        self.split_seed = split_seed
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "OptunaForest":
        X_train, _, y_train, _ = train_test_split(
            X, y, stratify=y, test_size=0.2, random_state=self.split_seed)

        def optuna_rf(trial: optuna.Trial) -> float:
            n_estimators = trial.suggest_categorical('n_estimators', list(range(110, 310, 10)))
            min_samples_leaf = trial.suggest_categorical('min_samples_leaf', list(range(7, 16, 1)))
            max_depth = trial.suggest_categorical('max_depth', list(range(5, 12, 1)))
            criterion = trial.suggest_categorical('criterion', ['entropy', 'gini'])
            model = ensemble.RandomForestClassifier(n_estimators=n_estimators,
                                                    min_samples_leaf=min_samples_leaf,
                                                    max_depth=max_depth,
                                                    criterion=criterion,
                                                    random_state=self.random_state)
            try:
                score = model_selection.cross_val_score(model, X_train, y_train,
                                                        cv=5, scoring="f1", n_jobs=N_JOBS).mean()
            except Exception:
                score = 0
            return float(score)

        optuna.logging.set_verbosity(optuna.logging.WARNING)
        study = optuna.create_study(study_name="RandomForestClassifier", direction="maximize",
                                    sampler=optuna.samplers.TPESampler(seed=self.random_state))
        study.optimize(optuna_rf, n_trials=N_TRIALS)
        self.best_params_ = study.best_params
        self.model_ = ensemble.RandomForestClassifier(random_state=self.random_state,
                                                      **study.best_params).fit(X_train, y_train)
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
    return Pipeline([("model", OptunaForest())])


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
