"""CES adapter: Kaggle kernel shivamb/costa-rica-poverty-exploration-kernel (E70, 04.11.2026).

costa-rican-household-poverty-prediction: the poverty level of a household, scored on
heads of household. The notebook's baseline LightGBM ("Part B: Modelling") re-expressed
as a scikit-learn Pipeline; the notebook is not executed. Cell numbers are those of
costa-rica-poverty-exploration-kernel.ipynb.

  features — every column of train.csv but Id and Target (cell 46), in the table's order.
  encode   — the text columns (idhogar, dependency, edjefe, edjefa: those pandas does not
             read as numbers) label encoded with codes fitted on train and test values
             together (cell 48). Like the author's encoder, it is fitted on every row at
             once: the training part and the holdout.
  model    — LightGBM lgb.train, multiclass on Target − 1 (cell 46), gbdt, 100 rounds,
             lr 0.01, 36 leaves, max_depth 44, feature_fraction 0.8, bagging_fraction 0.8
             every 5 rounds, lambda_l2 1.0 (cell 52), fitted on 80 % of the rows it is given,
             split by train_test_split(test_size=0.2, random_state=1) (cell 50); the other
             20 % is a validation set for early stopping after 2000 rounds, which never fires
             in 100 rounds; the prediction uses best_iteration (cell 54), the round of least
             validation multi_logloss. The class is the argmax + 1 (cell 54).

Seeds: the author sets none, so LightGBM uses its default seeds (bagging_seed 3,
feature_fraction_seed 2). The model seed s sets bagging_seed 3 + s and
feature_fraction_seed 2 + s, so seed 0 is the author's model exactly; the validation
split keeps the author's random_state 1. The author trains on every person, not only on
heads of household, and so does the adapter.

Behaviour on today's libraries (20.10/7), the same as the E71 check gives the original:
LightGBM 4 takes early stopping and logging as callbacks and leaves the training set out
of early stopping, so best_iteration is the best round on the validation set; LightGBM 2
of 2018 (unverified, not run) took the last round when stopping did not fire — over
100 rounds at lr 0.01 the two coincide when validation loss falls throughout.
num_threads is CES_N_JOBS instead of the author's −1 (all cores).

Not carried over: the exploration and plots of Part A (cells 3–44, they write columns to
a train that cell 46 reads again), the submission file (cell 54).

Evaluation: the competition's holdout is a fifth of the households, whole (20.10/9);
macro F1 and predictions on its heads of household, as the competition scores them.
"""

import os
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "shivamb/costa-rica-poverty-exploration-kernel"
COMPETITION = "costa-rican-household-poverty-prediction"
TASK = "ordinal"
TARGET = "Target"
GROUP = "idhogar"
METRIC = "macro_f1"
MSS_COLUMNS = ("meaneduc", "SQBmeaned", "SQBdependency")  # 20.10/4, group key excluded
# The LightGBM settings live inside the wrapper; mpfi moves them by name (PPS).
MODEL_PARAMS = ("num_leaves", "min_child_samples")
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))

PARAMS = {'boosting_type': 'gbdt', 'objective': 'multiclass', 'metric': 'multi_logloss',
          'num_class': 4, 'max_depth': 44, 'learning_rate': 0.01,
          'feature_fraction': 0.8, 'bagging_fraction': 0.8, 'bagging_freq': 5,
          'lambda_l2': 1.0, 'verbose': -1}


class JointLabelEncoder(BaseEstimator, TransformerMixin):
    """Cells 46 and 48: drop Id, label encode the text columns over all rows given to fit."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "JointLabelEncoder":
        features = X.drop(columns=["Id"], errors="ignore")
        self.classes_ = {
            c: LabelEncoder().fit(list(features[c].values)).classes_
            for c in features.columns
            if not pd.api.types.is_numeric_dtype(features[c])
        }
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = X.drop(columns=["Id"], errors="ignore").copy()
        for column, classes in self.classes_.items():
            out[column] = np.searchsorted(classes, out[column].astype(str).to_numpy(dtype=object))
        return out


class BaselineLightGBM(ClassifierMixin, BaseEstimator):
    """Cells 50–54: lgb.train on 80 % of the rows, the rest a validation set."""

    def __init__(self, num_rounds: int = 100, stopping_rounds: int = 2000, valid_seed: int = 1,
                 random_state: int = 0, num_leaves: int = 36, min_child_samples: int = 20) -> None:
        self.num_rounds = num_rounds
        self.stopping_rounds = stopping_rounds
        self.valid_seed = valid_seed
        self.random_state = random_state
        self.num_leaves = num_leaves
        self.min_child_samples = min_child_samples

    def fit(self, X: pd.DataFrame, y: Any) -> "BaselineLightGBM":
        self.classes_ = np.unique(y)
        X_fit, X_valid, y_fit, y_valid = train_test_split(
            np.asarray(X, dtype=float), np.asarray(y), test_size=0.2, random_state=self.valid_seed
        )
        params = {**PARAMS, "num_threads": N_JOBS, "num_leaves": self.num_leaves,
                  "min_child_samples": self.min_child_samples,
                  "bagging_seed": 3 + self.random_state,
                  "feature_fraction_seed": 2 + self.random_state}
        fit_set = lgb.Dataset(X_fit, y_fit)
        self.booster_ = lgb.train(
            params, fit_set, num_boost_round=self.num_rounds,
            valid_sets=[fit_set, lgb.Dataset(X_valid, y_valid)],
            callbacks=[lgb.early_stopping(self.stopping_rounds, verbose=False)],
        )
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return self.booster_.predict(
            np.asarray(X, dtype=float), num_iteration=self.booster_.best_iteration
        )

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.classes_[self.predict_proba(X).argmax(axis=1)]


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    return Pipeline([("encode", JointLabelEncoder()), ("model", BaselineLightGBM())])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed, group=GROUP)
    train, held = frame.loc[~test], frame.loc[test]
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    prepare, model = pipeline[:-1], pipeline.steps[-1][1]
    features = prepare.fit_transform(pd.concat([train, held]).drop(columns=[TARGET]))
    fit_rows, held_rows = features.iloc[:len(train)], features.iloc[len(train):]
    model.fit(fit_rows, train[TARGET].to_numpy() - 1)
    heads_held = (held['parentesco1'] == 1).to_numpy()
    predicted = model.predict(held_rows[heads_held]) + 1
    metric = f1_score(held[TARGET].to_numpy()[heads_held], predicted, average='macro')
    return RunResult(float(metric), held.index[heads_held].to_numpy(), predicted)
