"""CES adapter: Kaggle kernel shahnawazakhtar/14th-place-private-lb-script (E71, 05.11.2026).

santander-customer-satisfaction: whether a customer is unsatisfied. The kernel's script
re-expressed as a scikit-learn Pipeline; the script itself is not executed. Line numbers
are those of 14th-place-private-lb-script.py.

  outliers — ID dropped (l. 29, 33), every -999999 replaced by 2 (l. 35–37).
  zeroes   — the count of zero values over the remaining columns, added last (l. 39–42).
  constant — a column with zero standard deviation on the training rows is dropped
             (l. 44–51).
  dedup    — a column equal (`np.array_equal`) to an earlier one is dropped (l. 55–65).
  select1  — SelectFromModel at its default threshold (mean importance) over a
             GradientBoostingClassifier with defaults (l. 68–77). The selected columns
             keep their order but are renamed after the least important columns, sorted
             by (importance, name) (l. 79–85): an author bug that renames, nothing more.
  pairs    — for every ordered pair (i, j) of the selected columns, (x_i − x_j) / x_i,
             in the author's loop order and under his names, after the selected columns
             (l. 87–93); inf → 999999, −inf → −999999, NaN → −1 (l. 95–100).
  select2  — the same SelectFromModel over a second GradientBoostingClassifier on every
             column of `pairs` (l. 102–110); the model gets the selected columns as a
             bare float64 matrix, as the author's fs.transform gives it.
  model    — ten XGBClassifier (560 trees, learning rate 0.0202047, depth 5, subsample
             0.6815, colsample_bytree 0.701, defaults otherwise), one per fold of an
             unshuffled 10-fold KFold, each fitted on nine folds; the prediction is the
             mean of their probabilities (l. 117–131).

Not carried over: the input listing (l. 20–21), shape and column prints (l. 53, 77, 110,
112–115), the out-of-fold predictions and their AUC (l. 117, 125, 127–130), which only
print; the submission file (l. 132).

Seeds: both GradientBoostingClassifier carry the author's random_state 1729 and the
boosters xgboost's default seed (0); every estimator gets the run's model seed. KFold is
unshuffled and has no seed.

Library drift (20.10/7): sklearn.cross_validation is gone; its KFold(n, n_folds=10)
gave the same contiguous folds as KFold(n_splits=10) today; xgboost builds `hist` trees.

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
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin, clone
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.feature_selection import SelectFromModel
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "shahnawazakhtar/14th-place-private-lb-script"
COMPETITION = "santander-customer-satisfaction"
TASK = "binary"
TARGET = "TARGET"
METRIC = "roc_auc"
MSS_COLUMNS = ("var15", "saldo_medio_var5_hace2", "saldo_medio_var5_ult1")  # 20.10/4
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))


class Outliers(BaseEstimator, TransformerMixin):
    def fit(self, X: pd.DataFrame, y: Any = None) -> "Outliers":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return X.drop(columns=["ID"], errors="ignore").replace(-999999, 2)


class Zeroes(BaseEstimator, TransformerMixin):
    def fit(self, X: pd.DataFrame, y: Any = None) -> "Zeroes":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return X.assign(zeroes=(X == 0).astype(int).sum(axis=1))


class DropConstant(BaseEstimator, TransformerMixin):
    def fit(self, X: pd.DataFrame, y: Any = None) -> "DropConstant":
        self.dropped_ = [c for c in X.columns if X[c].std() == 0]
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return X.drop(columns=self.dropped_)


class DropDuplicates(BaseEstimator, TransformerMixin):
    def fit(self, X: pd.DataFrame, y: Any = None) -> "DropDuplicates":
        cols = X.columns
        dropped = []
        for i in range(len(cols) - 1):
            v = X[cols[i]].to_numpy()
            for j in range(i + 1, len(cols)):
                if np.array_equal(v, X[cols[j]].to_numpy()):
                    dropped.append(cols[j])
        self.dropped_ = dropped
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return X.drop(columns=self.dropped_)


class BoostedSelection(BaseEstimator, TransformerMixin):
    """SelectFromModel over a GradientBoostingClassifier; `rename` repeats l. 79–85."""

    def __init__(self, random_state: int = 1729, rename: bool = False) -> None:
        self.random_state = random_state
        self.rename = rename

    def fit(self, X: pd.DataFrame, y: Any) -> "BoostedSelection":
        clf = GradientBoostingClassifier(random_state=self.random_state).fit(X, y)
        self.selector_ = SelectFromModel(clf, prefit=True)
        cols = X.columns.values.tolist()
        kept = int(self.selector_.get_support().sum())
        self.names_ = [col for importance, col in sorted(zip(clf.feature_importances_, cols))][:kept]
        return self

    def transform(self, X: pd.DataFrame) -> Any:
        selected = self.selector_.transform(X)
        if not self.rename:
            return selected
        out = pd.DataFrame(selected)
        out.columns = self.names_
        return out


class PairChanges(BaseEstimator, TransformerMixin):
    def fit(self, X: pd.DataFrame, y: Any = None) -> "PairChanges":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        names = list(X.columns)
        new: dict[str, pd.Series] = {}
        for a in names:
            for b in names:
                new[a + "_SUBTRACT_" + b + "DIVIDE" + a] = (X[a] - X[b]) / X[a]
        out = pd.concat([X, pd.DataFrame(new, index=X.index)], axis=1)
        return out.replace(np.inf, 999999).replace(-np.inf, -999999).replace(np.nan, -1)


class FoldMean(ClassifierMixin, BaseEstimator):
    def __init__(self, estimator: Any = None, n_splits: int = 10) -> None:
        self.estimator = estimator
        self.n_splits = n_splits

    def fit(self, X: Any, y: Any) -> "FoldMean":
        X, y = np.asarray(X), np.asarray(y)
        self.classes_ = np.unique(y)
        folds = KFold(n_splits=self.n_splits)
        self.models_ = [clone(self.estimator).fit(X[rows], y[rows]) for rows, _ in folds.split(X)]
        return self

    def predict_proba(self, X: Any) -> np.ndarray:
        positive = np.average(np.array([m.predict_proba(X)[:, 1] for m in self.models_]), axis=0)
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
    model = XGBClassifier(
        n_estimators=560,
        learning_rate=0.0202047,
        max_depth=5,
        subsample=0.6815,
        colsample_bytree=0.701,
        random_state=0,
        n_jobs=N_JOBS,
    )
    return Pipeline(
        [
            ("outliers", Outliers()),
            ("zeroes", Zeroes()),
            ("constant", DropConstant()),
            ("dedup", DropDuplicates()),
            ("select1", BoostedSelection(rename=True)),
            ("pairs", PairChanges()),
            ("select2", BoostedSelection()),
            ("model", FoldMean(model)),
        ]
    )


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    features = frame.drop(columns=[TARGET])
    pipeline.fit(features.loc[~test], frame.loc[~test, TARGET].to_numpy())
    probabilities = pipeline.predict_proba(features.loc[test])[:, 1]
    metric = roc_auc_score(frame.loc[test, TARGET], probabilities)
    share = float(frame.loc[~test, TARGET].mean())
    labels = kaggle.labels_at_share(probabilities, share)
    return RunResult(float(metric), frame.index[test].to_numpy(), labels)
