"""CES adapter: Kaggle kernel cast42/xgboost-with-early-stopping (E70, 31.10.2026).

santander-customer-satisfaction: whether a customer is unsatisfied. The kernel's script
re-expressed as a scikit-learn Pipeline; the script itself is not executed. Line numbers
are those of xgboost-with-early-stopping.py.

  fix      — ID is the index, not a feature (`index_col=0`, l. 10); -999999 is replaced
             by 2 in the training table only (l. 19): the test table keeps it (l. 144–155),
             so the step replaces when it is fitted and passes rows through after.
  zeros    — n0, the count of zero values over the features of the row (l. 32, 144).
  pca      — two principal components of the features (n0 included), each column scaled
             to unit L2 norm first, added as PCA1 and PCA2 (l. 43–47). The author fits a
             new PCA on the test table (`pca.fit_transform(test_normalized)`, l. 149–153),
             so this step fits one on whatever rows it transforms.
  select   — the columns both selectors keep at percentile 75 (l. 53–81): chi2 on the
             columns standardised and binarised at zero, and f_classif on the columns
             as they are; fitted on the whole training table, before the author's split.
  model    — XGBClassifier (depth 5, up to 1000 trees, learning rate 0.1, subsample 1,
             colsample_bytree 0.5, min_child_weight 3, reg_alpha 0.03, missing
             9999999999, seed 1301, l. 127–137), scale_pos_weight the ratio of positives
             to negatives of the training table (l. 89, kept as written: below 1, it
             weights the rare class down). It is trained on 60 % of the training table,
             a stratified split with random_state 1301 (l. 83–84), and stops after 50
             rounds without a better AUC on the other 40 % (l. 139–140). The score uses
             the first `best_iteration` trees (`ntree_limit=clf.best_iteration`, l. 155),
             one fewer than the best round, as written.

Not carried over: the printouts of shapes and selected features, the "Overall AUC" on
all training rows (l. 142), the submission file (l. 157–158) and the feature-importance
plot (l. 160–168); commented-out alternatives (l. 24–26, 34–37, 57–62, 91–124).

Library drift (20.10/7): `cross_validation.train_test_split` is today's
`model_selection.train_test_split`; xgboost takes early stopping and the metric on the
estimator, and `ntree_limit` is `iteration_range=(0, best_iteration)`. PCA without a
solver choice is today's "auto" (exact covariance eigendecomposition at these shapes).
The run's model seed reaches the xgboost seed; the author's validation split stays at
1301, as the seed of the noise run of the original is changed only in the model.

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
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectPercentile, chi2, f_classif
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import Binarizer, normalize, scale
from xgboost import XGBClassifier

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "cast42/xgboost-with-early-stopping"
COMPETITION = "santander-customer-satisfaction"
TASK = "binary"
TARGET = "TARGET"
METRIC = "roc_auc"
MSS_COLUMNS = ("var15", "saldo_medio_var5_hace2", "saldo_medio_var5_ult1")  # 20.10/4
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))


class TrainingFix(BaseEstimator, TransformerMixin):
    def fit(self, X: pd.DataFrame, y: Any = None) -> "TrainingFix":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return X.drop(columns=["ID"], errors="ignore")

    def fit_transform(self, X: pd.DataFrame, y: Any = None, **fit_params: Any) -> pd.DataFrame:
        return self.fit(X, y).transform(X).replace(-999999, 2)


class CountZeros(BaseEstimator, TransformerMixin):
    def fit(self, X: pd.DataFrame, y: Any = None) -> "CountZeros":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = X.copy()
        out["n0"] = (X == 0).sum(axis=1)
        return out


class OwnRowsPCA(BaseEstimator, TransformerMixin):
    def __init__(self, n_components: int = 2) -> None:
        self.n_components = n_components

    def fit(self, X: pd.DataFrame, y: Any = None) -> "OwnRowsPCA":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        projected = PCA(n_components=self.n_components).fit_transform(normalize(X, axis=0))
        out = X.copy()
        out["PCA1"] = projected[:, 0]
        out["PCA2"] = projected[:, 1]
        return out


class Chi2AndFClassif(BaseEstimator, TransformerMixin):
    def __init__(self, percentile: int = 75) -> None:
        self.percentile = percentile

    def fit(self, X: pd.DataFrame, y: Any) -> "Chi2AndFClassif":
        binary = Binarizer().fit_transform(scale(X))
        by_chi2 = SelectPercentile(chi2, percentile=self.percentile).fit(binary, y).get_support()
        by_f = SelectPercentile(f_classif, percentile=self.percentile).fit(X, y).get_support()
        self.features_ = [f for f, s in zip(X.columns, by_chi2 & by_f) if s]
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return X[self.features_]


class EarlyStoppedXGB(ClassifierMixin, BaseEstimator):
    """L. 83–84, 89, 139–140, 155: stopping on 40 % of the rows it is given."""

    def __init__(self, estimator: Any = None, valid_size: float = 0.4,
                 valid_seed: int = 1301) -> None:
        self.estimator = estimator
        self.valid_size = valid_size
        self.valid_seed = valid_seed

    def fit(self, X: pd.DataFrame, y: Any) -> "EarlyStoppedXGB":
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        ratio = float(np.sum(y == 1)) / np.sum(y == 0)
        X_fit, X_valid, y_fit, y_valid = train_test_split(
            X, y, random_state=self.valid_seed, stratify=y, test_size=self.valid_size
        )
        self.model_ = clone(self.estimator).set_params(scale_pos_weight=ratio)
        self.model_.fit(X_fit, y_fit, eval_set=[(X_fit, y_fit), (X_valid, y_valid)],
                        verbose=False)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return self.model_.predict_proba(X, iteration_range=(0, self.model_.best_iteration))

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
        missing=9999999999,
        max_depth=5,
        n_estimators=1000,
        learning_rate=0.1,
        n_jobs=N_JOBS,
        subsample=1.0,
        colsample_bytree=0.5,
        min_child_weight=3,
        reg_alpha=0.03,
        random_state=1301,
        early_stopping_rounds=50,
        eval_metric="auc",
    )
    return Pipeline(
        [
            ("fix", TrainingFix()),
            ("zeros", CountZeros()),
            ("pca", OwnRowsPCA()),
            ("select", Chi2AndFClassif()),
            ("model", EarlyStoppedXGB(model)),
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
