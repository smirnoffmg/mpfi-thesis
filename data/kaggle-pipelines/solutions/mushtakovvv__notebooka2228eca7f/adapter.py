"""CES adapter: Kaggle kernel mushtakovvv/notebooka2228eca7f (E70, 20.10.2026).

springleaf-marketing-response: whether a customer responds to a mailing. The notebook
(a course homework) tries two models and concludes that the boosting one is stronger
(markdown cells 31 and 46: public 0.78404 against 0.77656 of the network); the boosting
model is carried over, as the pilots carried over the model a repository named as
chosen. Cell numbers are those of the .ipynb; the notebook is not executed.

  select   — columns entirely empty, constant, or more than 98 % empty are dropped
             (cell 17); a column is categorical if boolean, text, or with at most 50
             distinct values, numeric otherwise (cell 18).
  encode   — numeric gaps filled with the median; categorical values as codes of the
             categories met in fitting, gaps as their own category, unseen as -1, fed to
             the model as numbers (cells 22–23).
  model    — the mean probability of five HistGradientBoostingClassifier (lr 0.08,
             120 iterations, depth 5, min_samples_leaf 50, l2 1.0), one per fold of a
             shuffled 5-fold StratifiedKFold (random_state 42), each with random_state
             seed + fold (cell 26): the author's test prediction averages the fold models.

The author chooses the columns and their kinds on the whole training table and fits
medians and categories per fold; here all of it is fitted on the training part, and
the medians and categories once, on the whole of it. Not carried over: EDA (cells
5–14, 19), the network (cells 32–46), the submission files.

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
ROC AUC, predictions are labels at the training
part's class share (20.10/5): the top share of scores is positive. Condition 3 of E70 is checked
against a prior-only DummyClassifier, the notebook kept no outputs.

Data: the competition's training frame as check-data built it (E65), cached as
<data_dir>/frame.parquet on first load.
"""

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin, clone
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "mushtakovvv/notebooka2228eca7f"
COMPETITION = "springleaf-marketing-response"
TASK = "binary"
TARGET = "target"
METRIC = "roc_auc"
MSS_COLUMNS = ("VAR_1082", "VAR_1180", "VAR_1081")  # 20.10/4
SPLIT_SEED = kaggle.SPLIT_SEED
MISSING = "__MISSING__"


class Select(BaseEstimator, TransformerMixin):
    def __init__(self, max_missing: float = 0.98, max_categories: int = 50) -> None:
        self.max_missing = max_missing
        self.max_categories = max_categories

    def fit(self, X: pd.DataFrame, y: Any = None) -> "Select":
        X = X.drop(columns=["ID"], errors="ignore")
        unique = X.nunique(dropna=False)
        missing = X.isna().mean()
        kept = [c for c in X.columns if unique[c] > 1 and missing[c] <= self.max_missing]
        categorical = [
            c
            for c in kept
            if pd.api.types.is_bool_dtype(X[c])
            or not pd.api.types.is_numeric_dtype(X[c])
            or unique[c] <= self.max_categories
        ]
        self.categorical_ = categorical
        self.numeric_ = [c for c in kept if c not in set(categorical)]
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return X[self.numeric_ + self.categorical_]


class Prepare(BaseEstimator, TransformerMixin):
    """Select and encode as one step: the encoder needs the kinds the selection chose."""

    def __init__(self, max_missing: float = 0.98, max_categories: int = 50) -> None:
        self.max_missing = max_missing
        self.max_categories = max_categories

    def fit(self, X: pd.DataFrame, y: Any = None) -> "Prepare":
        self.select_ = Select(self.max_missing, self.max_categories).fit(X)
        chosen = self.select_.transform(X)
        self.medians_ = chosen[self.select_.numeric_].median()
        self.categories_ = {
            c: pd.Index(chosen[c].astype("string").fillna(MISSING).unique())
            for c in self.select_.categorical_
        }
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        numeric = X[self.select_.numeric_].fillna(self.medians_).astype(np.float32).to_numpy()
        codes = [
            pd.Categorical(X[c].astype("string").fillna(MISSING), categories=cats)
            .codes.astype(np.float32)
            for c, cats in self.categories_.items()
        ]
        return np.hstack([numeric, np.column_stack(codes)]) if codes else numeric


class FoldAverage(ClassifierMixin, BaseEstimator):
    """The author's test prediction: the mean of one model per cross-validation fold."""

    def __init__(self, estimator: Any = None, n_splits: int = 5, fold_seed: int = 42) -> None:
        self.estimator = estimator
        self.n_splits = n_splits
        self.fold_seed = fold_seed

    def fit(self, X: np.ndarray, y: Any) -> "FoldAverage":
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        folds = StratifiedKFold(self.n_splits, shuffle=True, random_state=self.fold_seed)
        base_seed = self.estimator.get_params()["random_state"]
        self.models_ = [
            clone(self.estimator).set_params(random_state=base_seed + fold).fit(X[rows], y[rows])
            for fold, (rows, _) in enumerate(folds.split(X, y), start=1)
        ]
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return np.mean([m.predict_proba(X) for m in self.models_], axis=0)

    def predict(self, X: np.ndarray) -> np.ndarray:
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
    model = HistGradientBoostingClassifier(
        learning_rate=0.08, max_iter=120, max_depth=5, min_samples_leaf=50,
        l2_regularization=1.0, random_state=42,
    )
    return Pipeline([("prepare", Prepare()), ("model", FoldAverage(model))])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    seeded = {
        k: model_seed for k in pipeline.get_params() if k.endswith("random_state")
    }
    pipeline = pipeline.set_params(**seeded)
    features = frame.drop(columns=[TARGET])
    pipeline.fit(features.loc[~test], frame.loc[~test, TARGET])
    probabilities = pipeline.predict_proba(features.loc[test])[:, 1]
    metric = roc_auc_score(frame.loc[test, TARGET], probabilities)
    share = float(frame.loc[~test, TARGET].mean())
    labels = kaggle.labels_at_share(probabilities, share)
    return RunResult(float(metric), frame.index[test].to_numpy(), labels)
