"""CES adapter: Kaggle kernel meghanar/bosch-production-line-simple-logistic-regression (E70, 03.11.2026).

bosch-production-line-performance: whether a part fails quality control. The notebook's
model re-expressed as a scikit-learn Pipeline; the notebook is not executed. Cell
numbers are those of bosch-production-line-simple-logistic-regression.ipynb.

  load     — train_numeric read with nrows=100000 (cell 1): the shared training part has
             80 000 rows, so every row of it is read; the test read (cell 18) likewise
             covers the whole holdout of 20 000.
  columns  — a column is kept if it has at least int(0.3 · rows) values in the training
             rows, then gaps are filled with 0 (cell 2); Id and Response are not features
             (cell 8, iloc[:, 1:-1]). Cell 2 sizes the threshold by `train_data_num`, a
             name the notebook never defines (a variable of the author's live session);
             it is read as the frame just loaded, `train_num`. The printed result
             supports it: on Kaggle's first 100 000 rows int(0.3 · 100 000) keeps the
             174 columns cell 2 prints, and only a frame of 97 387–155 049 rows would.
             The same patch is in the original (02.11 e).
  model    — the training rows split by class, 40 000 of class 0 drawn without and
             60 000 of class 1 with replacement, class 0 first (cells 6–7); a random
             forest (random_state 0) picks the columns of importance ≥ 0.01
             (SelectFromModel, cells 9–12); 70 % of the resampled rows
             (train_test_split, random_state 42, cell 13) fit LogisticRegression(l2,
             saga, random_state 42) on the picked columns (cell 14).

Seeds (01.11 a): the two draws of cell 7 are unseeded; here they take the model seed.
The forest takes the model seed, the split and the logistic regression 42 + model seed,
so model seed 0 is the author's 0 and 42. The forest has today's default 100 trees (the
author's sklearn had 10) and max_features "sqrt" (the author's "auto", the same for a
classifier); the original runs on the same versions (20.10/7).

Not carried over: the class counts and plots (cells 3–5, 7), feature importances plot
(cell 10), scores on the 30 % validation, confusion matrix, report and ROC plot
(cells 14–17), the submission of 0/1 labels at 0.5 (cells 18–19): the decision is taken
at the class share (20.10/5).

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
ROC AUC, predictions are labels at the training part's class share (20.10/5).
None of the shared MSS columns (20.10/4) survives the author's column filter, so MSS
is expected to leave this pipeline's predictions unchanged.
"""

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectFromModel
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "meghanar/bosch-production-line-simple-logistic-regression"
COMPETITION = "bosch-production-line-performance"
TASK = "binary"
TARGET = "Response"
METRIC = "roc_auc"
MSS_COLUMNS = ("L1_S24_F1316", "L1_S25_F2877", "L1_S24_F1255")  # 20.10/4
# The forest and the logistic regression are built inside the wrapper; mpfi moves these by name (PPS).
MODEL_PARAMS = ("threshold", "C")
SPLIT_SEED = kaggle.SPLIT_SEED
AUTHOR_OFFSET = 42


class FilledColumns(BaseEstimator, TransformerMixin):
    """Cell 2 and the Id drop of cell 8."""

    def __init__(self, share: float = 0.3) -> None:
        self.share = share

    def fit(self, X: pd.DataFrame, y: Any = None) -> "FilledColumns":
        counts = X.notna().sum()
        kept = counts[counts >= int(len(X) * self.share)].index
        self.columns_ = [c for c in kept if c != "Id"]
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return X[self.columns_].fillna(0)


class ResampledForestLogistic(ClassifierMixin, BaseEstimator):
    """Cells 6–14: resampling, forest column choice, logistic regression on 70 %."""

    def __init__(self, n_under: int = 40000, n_over: int = 60000, threshold: float = 0.01,
                 test_size: float = 0.3, C: float = 1.0, random_state: int = 0) -> None:
        self.n_under = n_under
        self.n_over = n_over
        self.threshold = threshold
        self.test_size = test_size
        self.C = C
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y: Any) -> "ResampledForestLogistic":
        y = pd.Series(np.asarray(y), index=X.index, name=TARGET)
        self.classes_ = np.unique(y)
        df = pd.concat([X, y], axis=1)
        under = df[df[TARGET] == 0].sample(self.n_under, random_state=self.random_state)
        over = df[df[TARGET] == 1].sample(self.n_over, replace=True, random_state=self.random_state)
        resampled = pd.concat([under, over], axis=0)
        X_r, y_r = resampled.drop(columns=[TARGET]), resampled[TARGET]
        self.selector_ = SelectFromModel(
            RandomForestClassifier(random_state=self.random_state), threshold=self.threshold
        ).fit(X_r, y_r)
        self.columns_ = list(X_r.columns[self.selector_.get_support(indices=True)])
        seed = AUTHOR_OFFSET + self.random_state
        X_fit, _, y_fit, _ = train_test_split(X_r[self.columns_], y_r, test_size=self.test_size,
                                              random_state=seed)
        self.lr_ = LogisticRegression(C=self.C, random_state=seed, solver='saga').fit(X_fit, y_fit)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return self.lr_.predict_proba(X[self.columns_])

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.lr_.predict(X[self.columns_])


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    return Pipeline([("columns", FilledColumns()), ("model", ResampledForestLogistic())])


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
