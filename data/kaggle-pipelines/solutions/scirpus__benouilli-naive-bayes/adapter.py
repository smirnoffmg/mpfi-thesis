"""CES adapter: Kaggle kernel scirpus/benouilli-naive-bayes (E70, 05.11.2026).

bnp-paribas-cardif-claims-management: whether a claim can be accelerated. The kernel's
script re-expressed as a scikit-learn Pipeline; the script itself is not executed. Line
numbers are those of benouilli-naive-bayes.py.

  encode — v22, v112, v125, v74, v1, v110 and v47 dropped (l. 22–28); every remaining text
           column is cast to str (a gap becomes the category 'nan'), one-hot coded by the
           sorted categories of the training rows (l. 8–17, 34–35; a holdout value unseen in
           training gets all zeros), a BernoulliNB (library defaults) is fitted on those
           indicators and the training target, and the column is replaced by the NB's
           probability of class 1, appended after the other columns (l. 36–43); everything
           cast to float, gaps filled with -1 (l. 45–49).
  model  — xgboost (binary:logistic, eta 0.01, min_child_weight 3, subsample 0.8,
           colsample_bytree 0.7, max_depth 10, logloss), 100 rounds with early stopping after
           50 on the last of its evaluation sets, which is the training matrix itself
           (l. 53–83); the holdout is scored with the booster as xgb.train returns it (l. 90).

The NB encoding is the author's in-sample target encoding computed from the training
part's target only (02.11 c). The author sets no xgboost seed (library default seed 0);
here the library default seed is replaced by the run's model seed.

Not carried over: the class counts and the printed categories (l. 100–101, 12, 23, 33),
the training-row predictions and their log loss (l. 84–88), and the two output files
(l. 107–108; the test file is the submission, its probabilities are what `run` returns).
Today's pandas reads text as its str dtype; the author's `dtype == 'object'` test (l. 32)
saw text as object, as the E71 original does with future.infer_string off (20.10/7).

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
ROC AUC, predictions are labels at the training part's class share (20.10/5).
"""

import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.metrics import roc_auc_score
from sklearn.naive_bayes import BernoulliNB
from sklearn.pipeline import Pipeline

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "scirpus/benouilli-naive-bayes"
COMPETITION = "bnp-paribas-cardif-claims-management"
TASK = "binary"
TARGET = "target"
METRIC = "roc_auc"
MSS_COLUMNS = ("v22", "v50", "v56")  # 20.10/4
# The XGBoost settings live inside the wrapper; mpfi moves them by name (PPS).
MODEL_PARAMS = ("max_depth", "min_child_weight")
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))
TODROP = ['v22', 'v112', 'v125', 'v74', 'v1', 'v110', 'v47']
ROUNDS = 100


def _is_text(column: pd.Series) -> bool:
    return column.dtype == object or pd.api.types.is_string_dtype(column)


def _as_str(column: pd.Series) -> np.ndarray:
    values = column.astype(object)
    return np.asarray(values.where(values.notna(), 'nan').map(str), dtype=object)


def _indicators(column: pd.Series, categories: np.ndarray) -> np.ndarray:
    return (_as_str(column)[:, None] == categories[None, :]).astype(np.int64)


class NaiveBayesEncoder(BaseEstimator, TransformerMixin):
    def fit(self, X: pd.DataFrame, y: Any) -> "NaiveBayesEncoder":
        frame = X.drop(columns=TODROP)
        self.features_ = [c for c in frame.columns if c != 'ID']
        self.text_ = [c for c in self.features_ if _is_text(frame[c])]
        self.categories_: dict[str, np.ndarray] = {}
        self.nb_: dict[str, BernoulliNB] = {}
        for col in self.text_:
            self.categories_[col] = np.unique(_as_str(frame[col]))
            self.nb_[col] = BernoulliNB().fit(_indicators(frame[col], self.categories_[col]), np.asarray(y))
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        numeric = [c for c in self.features_ if c not in self.text_]
        encoded = {col: self.nb_[col].predict_proba(_indicators(X[col], self.categories_[col]))[:, 1]
                   for col in self.text_}
        out = pd.concat([X[numeric].astype(float), pd.DataFrame(encoded, index=X.index)], axis=1)
        return out.fillna(-1).to_numpy(dtype=float)


class EarlyStoppedXGB(ClassifierMixin, BaseEstimator):
    def __init__(self, random_state: int = 0, max_depth: int = 10, min_child_weight: float = 3.0) -> None:
        self.random_state = random_state
        self.max_depth = max_depth
        self.min_child_weight = min_child_weight

    def fit(self, X: Any, y: Any) -> "EarlyStoppedXGB":
        self.classes_ = np.unique(y)
        params = {"objective": "binary:logistic", "eta": 0.01, "min_child_weight": self.min_child_weight,
                  "subsample": 0.8, "colsample_bytree": 0.7, "silent": 1, "max_depth": self.max_depth,
                  "eval_metric": "logloss", "seed": self.random_state, "nthread": N_JOBS}
        dvisibletrain = xgb.DMatrix(X, y)
        dblindtrain = xgb.DMatrix(X, y)
        self.booster_ = xgb.train(params, dvisibletrain, ROUNDS,
                                  evals=[(dblindtrain, 'eval'), (dvisibletrain, 'train')],
                                  early_stopping_rounds=50, verbose_eval=False)
        return self

    def predict_proba(self, X: Any) -> np.ndarray:
        positive = self.booster_.predict(xgb.DMatrix(X))
        return np.column_stack([1 - positive, positive])


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    return Pipeline([("encode", NaiveBayesEncoder()), ("model", EarlyStoppedXGB())])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    train = frame.loc[~test]
    pipeline.fit(train.drop(columns=[TARGET]), train[TARGET].to_numpy())
    probabilities = pipeline.predict_proba(frame.loc[test].drop(columns=[TARGET]))[:, 1]
    metric = roc_auc_score(frame.loc[test, TARGET], probabilities)
    labels = kaggle.labels_at_share(probabilities, float(train[TARGET].mean()))
    return RunResult(float(metric), frame.index[test].to_numpy(), labels)
