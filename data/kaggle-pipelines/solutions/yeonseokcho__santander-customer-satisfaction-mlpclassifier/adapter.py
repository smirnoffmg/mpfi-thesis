"""CES adapter: Kaggle kernel yeonseokcho/santander-customer-satisfaction-mlpclassifier (E70, 01.11.2026).

santander-customer-satisfaction: whether a customer is unsatisfied. The notebook's one
submission (cells 79–92) comes from `mlp` as cell 72 leaves it; that model and the
preparation feeding it are re-expressed here as a scikit-learn Pipeline; the notebook is
not executed. Cell numbers are those of santander-customer-satisfaction-mlpclassifier.ipynb.

  frame    — every column but ID and TARGET (cell 7 for train, cell 81 for test).
  trim     — per column, values below its 1 % or above its 99 % quantile become gaps,
             and gaps are filled with the median of what is left (cells 38–39, 43);
             the quantiles and medians are those of the rows being transformed — the
             training rows when fitting, the holdout when predicting — because the
             author trims and fills the test table with its own statistics (cells 83–86).
  select   — VarianceThreshold(0) fitted on the trimmed training rows (cells 51, 55),
             applied to the test rows (cell 88).
  scale    — StandardScaler, again of the rows being transformed: fitted on the
             training rows (cell 58) and refitted on the test rows (cell 89,
             `scaler.fit_transform(test_selected)`).
  model    — KFold(5, shuffle, random_state 2309) over the training rows; the loop of
             cell 61 leaves the last fold's training part, on which
             MLPClassifier(hidden_layer_sizes=(100, 100, 100), max_iter 50, alpha 1e-4,
             solver sgd, tol 1e-4, random_state 2210) is fitted (cell 72); the score is
             its probability of the positive class (cell 90 predicts with it).

Kept as written: the holdout's own quantiles, medians and scaling (cells 83–89), so a
holdout row's features depend on the other holdout rows, as the author's test rows do.
The fold split keeps the author's seed 2309; the run's model seed replaces the MLP's 2210.
The MLP stops at max_iter 50 without converging, as in the author's run.

Not carried over: listing of input files (cell 0), info, gaps and missingno plots (cells
4–6, 8, 41, 44, 85, 87), the first standardisation, split and the two MLPs on all 369
columns (cells 10–33), whose models the submission does not use, the quantile table and
summaries (cells 36, 40, 82), correlations with the target (cells 45–49), counts of
selected columns (cells 52–54, 56, 59), the small MLP of cells 65–70 (replaced by cell 72
before the submission), the loss curve, confusion matrices, reports and label AUC
(cells 73–77). The author submits `predict` labels at 0.5; here the probabilities are kept
for the metric.

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
ROC AUC, predictions are labels at the training part's class share (20.10/5).

Data: the competition's training frame as check-data built it (E65), cached as
<data_dir>/frame.parquet on first load.
"""

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.feature_selection import VarianceThreshold
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "yeonseokcho/santander-customer-satisfaction-mlpclassifier"
COMPETITION = "santander-customer-satisfaction"
TASK = "binary"
TARGET = "TARGET"
METRIC = "roc_auc"
MSS_COLUMNS = ("var15", "saldo_medio_var5_hace2", "saldo_medio_var5_ult1")  # 20.10/4
# The MLP is built inside the last-fold wrapper; mpfi moves its settings by name (PPS).
MODEL_PARAMS = ("alpha", "max_iter")
SPLIT_SEED = kaggle.SPLIT_SEED

AUTHOR_SEED = 2210
CV_SEED = 2309
N_SPLITS = 5
LOW, HIGH = 0.01, 0.99


class OwnQuantileTrim(BaseEstimator, TransformerMixin):
    """Cells 38–43 and 83–86: trimmed to the batch's own 1–99 % range, gaps to its median."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "OwnQuantileTrim":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        quant = X.quantile([LOW, HIGH])
        kept = X.where((X >= quant.loc[LOW]) & (X <= quant.loc[HIGH]))
        return kept.fillna(kept.median())


class OwnScaler(BaseEstimator, TransformerMixin):
    """Cells 58 and 89: standardised with the statistics of the rows being transformed."""

    def fit(self, X: Any, y: Any = None) -> "OwnScaler":
        return self

    def transform(self, X: Any) -> np.ndarray:
        return StandardScaler().fit_transform(X)


class LastFoldMLP(ClassifierMixin, BaseEstimator):
    """Cells 61 and 72: the MLP fitted on the training part of the last of five folds."""

    def __init__(self, cv_seed: int = CV_SEED, random_state: int = AUTHOR_SEED,
                 alpha: float = 0.0001, max_iter: int = 50) -> None:
        self.cv_seed = cv_seed
        self.random_state = random_state
        self.alpha = alpha
        self.max_iter = max_iter

    def fit(self, X: np.ndarray, y: Any) -> "LastFoldMLP":
        y = np.asarray(y)
        folds = KFold(n_splits=N_SPLITS, shuffle=True, random_state=self.cv_seed)
        tr_idx, _ = list(folds.split(X))[-1]
        self.model_ = MLPClassifier(hidden_layer_sizes=(100, 100, 100), max_iter=self.max_iter,
                                    alpha=self.alpha, solver="sgd", random_state=self.random_state,
                                    tol=0.0001)
        self.model_.fit(X[tr_idx], y[tr_idx])
        self.classes_ = self.model_.classes_
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.model_.predict_proba(X)

    def predict(self, X: np.ndarray) -> np.ndarray:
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
    return Pipeline(
        [
            ("trim", OwnQuantileTrim()),
            ("select", VarianceThreshold(threshold=0)),
            ("scale", OwnScaler()),
            ("model", LastFoldMLP()),
        ]
    )


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    features = frame.drop(columns=[TARGET, "ID"])
    pipeline.fit(features.loc[~test], frame.loc[~test, TARGET])
    probabilities = pipeline.predict_proba(features.loc[test])[:, 1]
    metric = roc_auc_score(frame.loc[test, TARGET], probabilities)
    labels = kaggle.labels_at_share(probabilities, float(frame.loc[~test, TARGET].mean()))
    return RunResult(float(metric), frame.index[test].to_numpy(), labels)
