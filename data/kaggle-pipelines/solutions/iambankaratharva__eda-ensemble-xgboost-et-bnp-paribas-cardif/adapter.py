"""CES adapter: Kaggle kernel iambankaratharva/eda-ensemble-xgboost-et-bnp-paribas-cardif (E70, 04.11.2026).

bnp-paribas-cardif-claims-management: whether a claim can be accelerated. The notebook's
last submission re-expressed as a scikit-learn Pipeline; the notebook is not executed.
Cell numbers are those of eda-ensemble-xgboost-et-bnp-paribas-cardif.ipynb.

  prepare — gaps take the column's most frequent value, the training part's for the
            training rows and the holdout's own for the holdout (cell 3); remaining gaps
            take the training means (cell 4, numeric columns); the 19 text columns label
            coded, each part by its own encoder (cell 6: the test is encoded on its own,
            so equal codes may name different categories — kept); log1p of every column
            whose skew on the training part exceeds 0.75, codes included (cell 7).
  filter  — the author's outlier loop over the training rows (cell 11), kept with its
            quirks: after a drop the remaining checks of the same pass look at the next
            row; a check that reaches a dropped or missing row fails, as in the notebook.
            Thresholds on v50, v10, v14, v34, v114, v21 are typed in by the author
            ("as seen from the pairplot", cell 10).
  scale   — StandardScaler fitted on the remaining training rows without ID and target
            (cells 12–13).
  model   — the blend 0.7 · ExtraTrees + 0.3 · CatBoost of the last submission written
            (cells 26, 31–32; 21.10/1): ExtraTreesClassifier (1000 trees, entropy,
            max_features 50, max_depth 35, min_samples_split 4, min_samples_leaf 2;
            cell 23) and CatBoostClassifier (Logloss, lr 0.03, 3000 iterations,
            l2_leaf_reg 3, subsample 0.66, rsm 0.2, depth 6, border_count 128,
            od_type Iter without an eval set, so no stopping; cell 24).

Seeds: the author leaves ExtraTrees unseeded and gives CatBoost random_seed 432013; here
both take the run's model seed (01.11 a), so the author's run is model seed 432013.

Not transferred: EDA, correlation matrix and plots (cells 2, 8–10, 14–16, printing only);
the unused 85/15 split (cell 17); both grid searches (cells 20, 22: they only print a
score and parameters, none is reused); the XGBoost model (cell 21) and the blends of
cell 25, which cell 26 overwrites before any submission is written; the first two
submissions (cells 27–30).

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
ROC AUC, predictions are labels at the training part's class share (20.10/5).

Data: the competition's training frame as check-data built it (E65), cached as
<data_dir>/frame.parquet on first load.
"""

import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from scipy.stats import skew
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "iambankaratharva/eda-ensemble-xgboost-et-bnp-paribas-cardif"
COMPETITION = "bnp-paribas-cardif-claims-management"
TASK = "binary"
TARGET = "target"
METRIC = "roc_auc"
MSS_COLUMNS = ("v22", "v50", "v56")  # 20.10/4
# The ExtraTrees and CatBoost settings live inside the blend; mpfi moves them by name (PPS).
MODEL_PARAMS = ("max_depth", "depth")
SPLIT_SEED = kaggle.SPLIT_SEED
AUTHOR_SEED = 432013

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))
CAT_COLS = ['v3', 'v22', 'v24', 'v30', 'v31', 'v47', 'v52', 'v56', 'v66', 'v71', 'v74', 'v75', 'v79',
            'v91', 'v107', 'v110', 'v112', 'v113', 'v125']
# (column, low, high) in the order of cell 11; None is a bound the author does not check.
OUTLIER_CHECKS = (('v50', 0, 3), ('v10', 0, 2.20), ('v14', 5, 18.5), ('v34', 0.5, 15),
                  ('v114', 3, None), ('v14', 4, None), ('v21', 0.5, 18))


def _codes(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()
    for column in CAT_COLS:
        frame[column] = LabelEncoder().fit_transform(frame[column])
    return frame


class AuthorPrepare(BaseEstimator, TransformerMixin):
    """Cells 3–7. Mode fill and label codes come from the part being transformed, as in the notebook."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorPrepare":
        filled = X.fillna(X.mode().iloc[0])
        self.means_ = filled.mean(numeric_only=True)
        coded = _codes(filled.fillna(value=self.means_))
        skewed = coded.apply(lambda x: skew(x.dropna()))
        self.skewed_ = list(skewed[skewed > 0.75].index)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        coded = _codes(X.fillna(X.mode().iloc[0]).fillna(value=self.means_))
        coded[self.skewed_] = np.log1p(coded[self.skewed_])
        return coded


def author_outliers(X: pd.DataFrame) -> np.ndarray:
    """Cell 11 on rows labelled 0..n-1 as read_csv labels them; True marks a kept row."""
    n = len(X)
    values = {c: X[c].to_numpy() for c, _, _ in OUTLIER_CHECKS}
    dropped = np.zeros(n, dtype=bool)

    def value(column: str, i: int) -> float:
        if i >= n or dropped[i]:
            raise KeyError(i)
        return float(values[column][i])

    for i in range(n):
        for column, low, high in OUTLIER_CHECKS:
            if (high is not None and value(column, i) > high) or (low is not None and value(column, i) < low):
                dropped[i] = True
                i += 1
    return ~dropped


class EtcCatBlend(ClassifierMixin, BaseEstimator):
    """Cells 23, 24 and 26: 0.7 · ExtraTrees + 0.3 · CatBoost."""

    def __init__(self, random_state: int = AUTHOR_SEED, max_depth: int = 35, depth: int = 6) -> None:
        self.random_state = random_state
        self.max_depth = max_depth
        self.depth = depth

    def fit(self, X: Any, y: Any) -> "EtcCatBlend":
        self.classes_ = np.unique(y)
        self.etc_ = ExtraTreesClassifier(n_estimators=1000, criterion='entropy', max_features=50,
                                         max_depth=self.max_depth, min_samples_split=4, min_samples_leaf=2,
                                         n_jobs=N_JOBS, random_state=self.random_state).fit(X, y)
        self.cat_ = CatBoostClassifier(loss_function='Logloss', eval_metric='Logloss', learning_rate=0.03,
                                       iterations=3000, l2_leaf_reg=3, random_seed=self.random_state,
                                       subsample=0.66, od_type='Iter', rsm=0.2, depth=self.depth,
                                       border_count=128, thread_count=N_JOBS, logging_level='Silent').fit(X, y)
        return self

    def predict_proba(self, X: Any) -> np.ndarray:
        positive = self.etc_.predict_proba(X)[:, 1] * 0.7 + self.cat_.predict_proba(X)[:, 1] * 0.3
        return np.column_stack([1 - positive, positive])

    def predict(self, X: Any) -> np.ndarray:
        return self.classes_[(self.predict_proba(X)[:, 1] >= 0.5).astype(int)]


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    return Pipeline([("prepare", AuthorPrepare()), ("scale", StandardScaler()), ("model", EtcCatBlend())])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    train = frame.loc[~test].reset_index(drop=True)
    X, y = train.drop(columns=[TARGET]), train[TARGET].to_numpy()
    held = frame.loc[test].drop(columns=[TARGET])
    steps = [step for _, step in pipeline.steps[:-1]]
    model = pipeline.steps[-1][1]
    for step in steps:
        if isinstance(step, StandardScaler):
            # Cells 11–12: the outlier loop, then ID dropped, before the scaler is fitted.
            keep = author_outliers(X)
            X, y = X.loc[keep], y[keep]
            X, held = X.drop(columns=['ID'], errors='ignore'), held.drop(columns=['ID'], errors='ignore')
        X, held = step.fit(X).transform(X), step.transform(held)
    model.fit(X, y)
    probabilities = model.predict_proba(held)[:, 1]
    metric = roc_auc_score(frame.loc[test, TARGET], probabilities)
    labels = kaggle.labels_at_share(probabilities, float(frame.loc[~test, TARGET].mean()))
    return RunResult(float(metric), frame.index[test].to_numpy(), labels)
