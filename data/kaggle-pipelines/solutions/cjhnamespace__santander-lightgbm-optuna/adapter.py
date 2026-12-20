"""CES adapter: Kaggle kernel cjhnamespace/santander-lightgbm-optuna (E70, 03.11.2026).

santander-customer-satisfaction: whether a customer is unsatisfied. The notebook's
LightGBM tuned by Optuna re-expressed as a scikit-learn Pipeline; the notebook is not
executed. Cell numbers are those of santander-lightgbm-optuna.ipynb.

  features — the author's feature code, kept as written (cells 16, 24, 27): columns with
             zero standard deviation on the training table are dropped (cell 16, before
             var3 is touched), var3's -999999 becomes 2, ID is dropped, and a column equal
             (`np.array_equal`) to an earlier one is dropped (cell 27). Like the author's
             train/test concatenation (cell 24), the duplicate search runs over every row
             at once: the training part first, the holdout after (`first_part` rows);
             the zero-deviation search sees the training rows only, as cell 16 does.
  model    — LGBMClassifier whose num_leaves (10–40), max_depth (30–70), learning_rate
             (1e-6–0.1, log), n_estimators (100–700), min_child_samples (70–160) and
             subsample (0.5–1 by 0.1) are chosen by an Optuna study of 50 trials,
             TPESampler(seed 10), maximising ROC AUC on a 20 % split (random_state 42)
             of the training rows, each trial stopping after 25 rounds without gain on
             that split (cells 31, 33–34); the best parameters are then refitted on all
             training rows without stopping (cells 37–38). The score is the probability
             of the positive class (cell 41).

The run's model seed is added to the author's sampler seed (10) and split seed (42);
seed 0 is the author's run. LightGBM itself gets no seed, as the author's: subsample
without subsample_freq draws no bags, so its seed would change nothing.

Behaviour on today's libraries (20.10/7), the same as the E71 check gives the original:
LightGBM 4 takes early stopping as a callback, not as a fit argument; Optuna's
suggest_loguniform and suggest_discrete_uniform are suggest_float with log and step,
which is what they call. LightGBM runs on CES_N_JOBS threads.

Not carried over: EDA and printouts (cells 5–14, 18, 22, 25, 28, 30), the parameter
importance plot (cell 35), the 5-fold cross-validation score (cell 37, it clones the
model and changes nothing), the feature importance plot (cell 39), the submission file.

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
ROC AUC, predictions are labels at the training part's class share (20.10/5).

Data: the competition's training frame as check-data built it (E65), cached as
<data_dir>/frame.parquet on first load.
"""

import os
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import optuna
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "cjhnamespace/santander-lightgbm-optuna"
COMPETITION = "santander-customer-satisfaction"
TASK = "binary"
TARGET = "TARGET"
METRIC = "roc_auc"
MSS_COLUMNS = ("var15", "saldo_medio_var5_hace2", "saldo_medio_var5_ult1")  # 20.10/4
# The LightGBM settings are chosen inside fit, out of reach; the study's own size is not.
MODEL_PARAMS = ("n_trials", "early_stopping_rounds")
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))
AUTHOR_SAMPLER_SEED = 10
AUTHOR_SPLIT_SEED = 42


class AuthorFeatures(BaseEstimator, TransformerMixin):
    """Cells 16, 24, 27 over every row; zero deviation is judged on the first part."""

    def __init__(self, first_part: int = 0) -> None:
        self.first_part = first_part

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorFeatures":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        train = X.iloc[: self.first_part or len(X)]
        drop_list = [c for c in train.columns if train[c].std() == 0]
        X = X.reset_index(drop=True).copy()
        X['var3'] = X['var3'].replace(-999999, 2)
        X = X.drop(drop_list, axis=1).drop('ID', axis=1)
        remove = []
        c = X.columns
        for i in range(len(c) - 1):
            v = X[c[i]].values
            for j in range(i + 1, len(c)):
                if np.array_equal(v, X[c[j]].values):
                    remove.append(c[j])
        return X.drop(remove, axis=1)


class OptunaLightGBM(ClassifierMixin, BaseEstimator):
    """Cells 31–38: the study on a 20 % split, then the best parameters on every row."""

    def __init__(self, n_trials: int = 50, early_stopping_rounds: int = 25, random_state: int = 0) -> None:
        self.n_trials = n_trials
        self.early_stopping_rounds = early_stopping_rounds
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y: Any) -> "OptunaLightGBM":
        y = pd.Series(np.asarray(y), index=X.index)
        X_train, X_valid, y_train, y_valid = train_test_split(
            X, y, test_size=0.2, random_state=AUTHOR_SPLIT_SEED + self.random_state)

        def objective_func(trial: optuna.Trial) -> float:
            params = {
                'num_leaves': trial.suggest_int('num_leaves', 10, 40),
                'max_depth': trial.suggest_int('max_depth', 30, 70),
                'learning_rate': trial.suggest_float("learning_rate", 1e-6, 1e-1, log=True),
                'n_estimators': trial.suggest_int('n_estimators', 100, 700),
                'min_child_samples': trial.suggest_int('min_child_samples', 70, 160),
                'subsample': trial.suggest_float('subsample', 0.5, 1, step=0.1)
            }
            model = LGBMClassifier(**params, n_jobs=N_JOBS, verbose=-1)
            lgbm_model = model.fit(X_train, y_train, eval_set=[(X_valid, y_valid)], eval_metric='auc',
                                   callbacks=[lgb.early_stopping(self.early_stopping_rounds, verbose=False)])
            return float(roc_auc_score(y_valid, lgbm_model.predict_proba(X_valid)[:, 1]))

        optuna.logging.set_verbosity(optuna.logging.WARNING)
        sampler = optuna.samplers.TPESampler(seed=AUTHOR_SAMPLER_SEED + self.random_state)
        study = optuna.create_study(direction='maximize', sampler=sampler)
        study.optimize(objective_func, n_trials=self.n_trials)
        self.best_params_ = study.best_trial.params
        self.model_ = LGBMClassifier(**self.best_params_, n_jobs=N_JOBS, verbose=-1)
        self.model_.fit(X, y, eval_metric='auc')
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
    return Pipeline([("features", AuthorFeatures()), ("model", OptunaLightGBM())])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    train, held = frame.loc[~test], frame.loc[test]
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    if "features" in pipeline.named_steps:
        pipeline.set_params(features__first_part=len(train))
    prepare, model = pipeline[:-1], pipeline.steps[-1][1]
    features = prepare.fit_transform(pd.concat([train, held]).drop(columns=[TARGET]))
    fit_rows, held_rows = features.iloc[:len(train)], features.iloc[len(train):]
    model.fit(fit_rows, train[TARGET].to_numpy())
    probabilities = model.predict_proba(held_rows)[:, 1]
    metric = roc_auc_score(held[TARGET], probabilities)
    labels = kaggle.labels_at_share(probabilities, float(train[TARGET].mean()))
    return RunResult(float(metric), held.index.to_numpy(), labels)
