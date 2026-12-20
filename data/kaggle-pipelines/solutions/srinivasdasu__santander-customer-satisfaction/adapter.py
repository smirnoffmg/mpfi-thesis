"""CES adapter: Kaggle kernel srinivasdasu/santander-customer-satisfaction (E70, 01.11.2026).

santander-customer-satisfaction: whether a customer is unsatisfied. The notebook's
written submission re-expressed as a scikit-learn Pipeline; the notebook itself is not
executed. Cell numbers are those of santander-customer-satisfaction.ipynb.

  constant — columns with a standard deviation of 0 on the training table are dropped
             (cells 33–34).
  dedup    — a column whose values `.equals` an earlier column's is dropped, the
             author's pairwise loop (cells 40–41); `.equals` also compares dtypes.
  variance — VarianceThreshold at 0.98·(1 − 0.98) = 0.0196, fitted on the training
             table (cells 45, 49).
  correl   — of each pair with |Pearson r| > 0.95 in the upper triangle the later
             column is dropped (cells 54, 56).
  var3     — -999999 in var3 replaced by 2, after the selection, in both tables
             (cell 71): the variance and correlation steps saw -999999.
  model    — the minority class resampled with replacement to 73012 rows (cell 84,
             `resample` from numpy's global generator, unseeded; here the run's model
             seed) and put before the majority rows; the author's split of that table,
             test_size 0.3, random_state 44 (cell 93); on its first 70 % a
             CalibratedClassifierCV(method="isotonic", cv=10) over XGBClassifier (depth
             6, 350 trees, learning rate 0.025, subsample 0.95, colsample_bytree 0.85,
             missing NaN, seed 4242; cell 117); the score is its probability of the
             positive class on the test table (cells 118–121, the submission written).

Kept as written: ID stays a feature (cells 90–91 drop only TARGET; the test table keeps
ID too, cell 118). 73012 is the majority count of Kaggle's whole train.csv (also of our
frame); on the shared training part the majority is smaller, so the resampled minority
outnumbers it. The author computes the four selections with TARGET as the last
column of the table: it is neither constant, nor equal to a column, nor of low variance,
and as the last column of the upper triangle it can only drop itself, so the steps here
see the features alone; test columns `[:-1]` of cell 49 are the same columns without
TARGET. Upsampling before the split puts copies of the same minority rows on both sides
of the author's 70/30 split; that inflates only his own scores (cell 106), the
submission model sees none of the test table.

Not carried over (21.10/1: the last written submission is submission1, cell 121): the
EDA, plots and printouts (cells 6–31, 39, 43, 46, 50, 52, 55, 57, 59, 61, 63, 65–66);
the "approximately constant" tables train_data_ac* (cells 36–38, 42, 51, 58, 72–74);
the outlier analysis that the author drops (cells 62–67); PCA (cells 76–82, 89); the
upsampled ac tables (87); the RandomForest SelectFromModel, whose selected_features
are never used (cells 95–97); the model comparison of seven classifiers on the author's
split (cells 100–107); the RandomForest submission, not written (cells 110–115).

Library drift (20.10/7): `seed=4242` and `nthread=4` are today's native aliases of
random_state and n_jobs; with the hist trees of xgboost 3 the thread count does not
change the trees. The run's model seed reaches both the resampling and xgboost.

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
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_selection import VarianceThreshold
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.utils import resample
from xgboost import XGBClassifier

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "srinivasdasu/santander-customer-satisfaction"
COMPETITION = "santander-customer-satisfaction"
TASK = "binary"
TARGET = "TARGET"
METRIC = "roc_auc"
MSS_COLUMNS = ("var15", "saldo_medio_var5_hace2", "saldo_medio_var5_ult1")  # 20.10/4
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))


class Keep(BaseEstimator, TransformerMixin):
    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return X[self.kept_]


class DropConstant(Keep):
    def fit(self, X: pd.DataFrame, y: Any = None) -> "DropConstant":
        self.kept_ = [c for c in X.columns if X[c].std() != 0]
        return self


class DropDuplicates(Keep):
    def fit(self, X: pd.DataFrame, y: Any = None) -> "DropDuplicates":
        columns = list(X.columns)
        duplicates = set()
        for i, first in enumerate(columns):
            for second in columns[i + 1:]:
                if X[first].equals(X[second]):
                    duplicates.add(second)
        self.kept_ = [c for c in columns if c not in duplicates]
        return self


class LowVariance(Keep):
    def __init__(self, threshold: float = 0.98 * (1 - 0.98)) -> None:
        self.threshold = threshold

    def fit(self, X: pd.DataFrame, y: Any = None) -> "LowVariance":
        support = VarianceThreshold(threshold=self.threshold).fit(X).get_support(indices=True)
        self.kept_ = list(X.columns[support])
        return self


class DropCorrelated(Keep):
    def __init__(self, threshold: float = 0.95) -> None:
        self.threshold = threshold

    def fit(self, X: pd.DataFrame, y: Any = None) -> "DropCorrelated":
        corr = X.corr().abs()
        upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
        dropped = {c for c in upper.columns if any(upper[c] > self.threshold)}
        self.kept_ = [c for c in X.columns if c not in dropped]
        return self


class Var3Fix(BaseEstimator, TransformerMixin):
    def fit(self, X: pd.DataFrame, y: Any = None) -> "Var3Fix":
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = X.copy()
        out["var3"] = out["var3"].replace(-999999, 2)
        return out


class UpsampledSplitFit(ClassifierMixin, BaseEstimator):
    """Cells 84, 90, 93, 117: minority resampled, the author's 70 % of that table fitted."""

    def __init__(self, estimator: Any = None, n_samples: int = 73012, test_size: float = 0.30,
                 split_seed: int = 44, random_state: int = 0) -> None:
        self.estimator = estimator
        self.n_samples = n_samples
        self.test_size = test_size
        self.split_seed = split_seed
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y: Any) -> "UpsampledSplitFit":
        y = pd.Series(np.asarray(y), index=X.index, name=TARGET)
        self.classes_ = np.unique(y)
        minority = resample(X[y == 1], replace=True, n_samples=self.n_samples,
                            random_state=self.random_state)
        upsampled = pd.concat([minority, X[y == 0]])
        labels = pd.concat([pd.Series(1, index=minority.index), y[y == 0]])
        X_fit, _, y_fit, _ = train_test_split(upsampled, labels, test_size=self.test_size,
                                              random_state=self.split_seed)
        self.model_ = clone(self.estimator).fit(X_fit, y_fit)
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
    xgb = XGBClassifier(missing=np.nan, max_depth=6, n_estimators=350, learning_rate=0.025,
                        n_jobs=N_JOBS, subsample=0.95, colsample_bytree=0.85, random_state=4242)
    return Pipeline(
        [
            ("constant", DropConstant()),
            ("dedup", DropDuplicates()),
            ("variance", LowVariance()),
            ("correl", DropCorrelated()),
            ("var3", Var3Fix()),
            ("model", UpsampledSplitFit(CalibratedClassifierCV(xgb, method="isotonic", cv=10))),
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
