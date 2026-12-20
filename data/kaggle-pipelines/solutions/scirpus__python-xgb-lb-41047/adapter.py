"""CES adapter: Kaggle kernel scirpus/python-xgb-lb-41047 (E70, 20.10.2026).

santander-customer-satisfaction: whether a customer is unsatisfied. The kernel's script
re-expressed as a scikit-learn Pipeline; the script itself is not executed. Line numbers
are those of python-xgb-lb-41047.py.

  zeros    — SumZeros, the count of zero values over the original features (l. 15–17).
  dedup    — a column equal to an earlier one is dropped (l. 19–28).
  constant — a column with zero standard deviation is dropped (l. 30–36).
  pca      — two principal components of the features, each column scaled to unit L2
             norm first, added as PCAOne and PCATwo (l. 37–43). The author normalises the
             test rows by their own column norms (`normalize(test[features], axis=0)`),
             so this step does the same with whatever rows it transforms. PCA had no
             solver choice before scikit-learn 0.18 (its docs: "Added in version 0.18.0")
             and the competition closed on 2016-05-02; the exact SVD is used.
  order    — the author inserts each new column at position 1, after ID (l. 16, 41–42), so
             the model sees PCATwo, PCAOne, SumZeros first. colsample_bytree picks columns
             by position, so the order is kept; the E71 check found it missing (20.10).
  model    — ten XGBoost models (binary:logistic, eta 0.03, subsample 0.8,
             colsample_bytree 0.7, depth 5, min_child_weight 1, 10 rounds), one per fold
             of an unshuffled 10-fold StratifiedKFold, each trained on nine folds; the
             prediction is the geometric mean of their probabilities (l. 115–176).

Kept as written: the list `tokeep` drops nothing — `set(tokeep).difference(features)`
names kept columns missing from the table, so every remaining feature is used
(l. 44–112); `num_rounds = 10` despite the note "Change num_rounds to 350" (l. 121–122);
early stopping after 50 rounds never fires within 10, so the held-out fold is not used.

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
ROC AUC, predictions are labels at the training
part's class share (20.10/5): the top share of scores is positive.

Data: the competition's training frame as check-data built it (E65), cached as
<data_dir>/frame.parquet on first load.
"""

import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin, clone
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import normalize
from xgboost import XGBClassifier

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "scirpus/python-xgb-lb-41047"
COMPETITION = "santander-customer-satisfaction"
TASK = "binary"
TARGET = "TARGET"
METRIC = "roc_auc"
MSS_COLUMNS = ("var15", "saldo_medio_var5_hace2", "saldo_medio_var5_ult1")  # 20.10/4
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))


class SumZeros(BaseEstimator, TransformerMixin):
    def fit(self, X: pd.DataFrame, y: Any = None) -> "SumZeros":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        features = X.drop(columns=["ID"], errors="ignore")
        out = features.copy()
        out.insert(0, "SumZeros", (features == 0).sum(axis=1))
        return out


class DropDuplicates(BaseEstimator, TransformerMixin):
    def fit(self, X: pd.DataFrame, y: Any = None) -> "DropDuplicates":
        seen = X.T.duplicated()
        self.dropped_ = list(X.columns[seen.to_numpy()])
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return X.drop(columns=self.dropped_)


class DropConstant(BaseEstimator, TransformerMixin):
    def fit(self, X: pd.DataFrame, y: Any = None) -> "DropConstant":
        self.dropped_ = list(X.columns[(X.std() == 0).to_numpy()])
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return X.drop(columns=self.dropped_)


class AddPCA(BaseEstimator, TransformerMixin):
    def __init__(self, n_components: int = 2) -> None:
        self.n_components = n_components

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AddPCA":
        self.pca_ = PCA(self.n_components, svd_solver="full").fit(normalize(X, axis=0))
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        projected = self.pca_.transform(normalize(X, axis=0))
        out = X.copy()
        out.insert(0, "PCAOne", projected[:, 0])
        out.insert(0, "PCATwo", projected[:, 1])
        return out


class FoldGeometricMean(ClassifierMixin, BaseEstimator):
    def __init__(self, estimator: Any = None, n_splits: int = 10) -> None:
        self.estimator = estimator
        self.n_splits = n_splits

    def fit(self, X: pd.DataFrame, y: Any) -> "FoldGeometricMean":
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        folds = StratifiedKFold(self.n_splits, shuffle=False)
        self.models_ = [
            clone(self.estimator).fit(X.iloc[rows], y[rows]) for rows, _ in folds.split(X, y)
        ]
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        positive = np.prod([m.predict_proba(X)[:, 1] for m in self.models_], axis=0)
        positive = np.power(positive, 1.0 / len(self.models_))
        return np.column_stack([1 - positive, positive])

    def predict(self, X: pd.DataFrame) -> np.ndarray:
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
    model = XGBClassifier(
        objective="binary:logistic",
        learning_rate=0.03,
        subsample=0.8,
        colsample_bytree=0.7,
        max_depth=5,
        min_child_weight=1,
        n_estimators=10,
        eval_metric="auc",
        random_state=0,
        n_jobs=N_JOBS,
    )
    return Pipeline(
        [
            ("zeros", SumZeros()),
            ("dedup", DropDuplicates()),
            ("constant", DropConstant()),
            ("pca", AddPCA()),
            ("model", FoldGeometricMean(model)),
        ]
    )


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    features = frame.drop(columns=[TARGET])
    pipeline.fit(features.loc[~test], frame.loc[~test, TARGET])
    probabilities = pipeline.predict_proba(features.loc[test])[:, 1]
    metric = roc_auc_score(frame.loc[test, TARGET], probabilities)
    share = float(frame.loc[~test, TARGET].mean())
    labels = kaggle.labels_at_share(probabilities, share)
    return RunResult(float(metric), frame.index[test].to_numpy(), labels)
