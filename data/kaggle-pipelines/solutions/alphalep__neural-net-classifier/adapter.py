"""CES adapter: Kaggle kernel alphalep/neural-net-classifier (E70, 04.11.2026).

santander-customer-satisfaction: whether a customer is unsatisfied. The kernel's script
re-expressed as a scikit-learn Pipeline; the script itself is not executed. Line numbers
are those of neural-net-classifier.py.

  constant — a column whose standard deviation on the training rows is zero is dropped
             (l. 36–43), fitted on the training rows.
  dedup    — a column equal to an earlier one (`np.array_equal`) is dropped (l. 45–56).
  scale    — StandardScaler fitted on the training rows, applied to both (l. 70–76).
  model    — MLPClassifier, hidden layers (32, 64, 32), relu, adam (default solver) with
             beta_1 0.9, beta_2 0.999, learning_rate_init 0.001, max_iter 5000,
             learning_rate 'adaptive', random_state 1235 (l. 78–83); the score is its
             probability of the positive class (l. 84).

ID is dropped before the model, as the author drops it (l. 60, 64); TARGET takes part in
the author's constant and duplicate scans of the training table (l. 38, 47), which can
only matter if a feature equals the target, and none does. learning_rate 'adaptive' acts
only with the sgd solver, so under adam it changes nothing (scikit-learn docs) — kept as
written. The run's model seed replaces the author's random_state 1235 (weights
initialisation and batch shuffling).

Not carried over: the commented-out feature list and its filters (l. 33, 61, 65), the
author's AUC on the training rows (l. 85) and the submission file (l. 87–88).

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
ROC AUC, predictions are labels at the training part's class share (20.10/5): the top
share of scores is positive.

Data: the competition's training frame as check-data built it (E65), cached as
<data_dir>/frame.parquet on first load.
"""

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.metrics import roc_auc_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "alphalep/neural-net-classifier"
COMPETITION = "santander-customer-satisfaction"
TASK = "binary"
TARGET = "TARGET"
METRIC = "roc_auc"
MSS_COLUMNS = ("var15", "saldo_medio_var5_hace2", "saldo_medio_var5_ult1")  # 20.10/4
SPLIT_SEED = kaggle.SPLIT_SEED
ID = "ID"


class DropConstant(BaseEstimator, TransformerMixin):
    def fit(self, X: pd.DataFrame, y: Any = None) -> "DropConstant":
        self.kept_ = [c for c in X.columns if X[c].std() != 0]
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return X[self.kept_]


class DropDuplicates(BaseEstimator, TransformerMixin):
    def fit(self, X: pd.DataFrame, y: Any = None) -> "DropDuplicates":
        columns = list(X.columns)
        dropped = set()
        for i in range(len(columns) - 1):
            v = X[columns[i]].to_numpy()
            for j in range(i + 1, len(columns)):
                if np.array_equal(v, X[columns[j]].to_numpy()):
                    dropped.add(columns[j])
        self.kept_ = [c for c in columns if c not in dropped]
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return X[self.kept_]


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    model = MLPClassifier(
        hidden_layer_sizes=(32, 64, 32), activation="relu", beta_1=0.9, beta_2=0.999,
        learning_rate_init=0.001, max_iter=5000, random_state=1235, learning_rate="adaptive",
    )
    return Pipeline(
        [
            ("constant", DropConstant()),
            ("dedup", DropDuplicates()),
            ("scale", StandardScaler()),
            ("model", model),
        ]
    )


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    features = frame.drop(columns=[TARGET, ID])
    pipeline.fit(features.loc[~test], frame.loc[~test, TARGET])
    probabilities = pipeline.predict_proba(features.loc[test])[:, 1]
    metric = roc_auc_score(frame.loc[test, TARGET], probabilities)
    share = float(frame.loc[~test, TARGET].mean())
    labels = kaggle.labels_at_share(probabilities, share)
    return RunResult(float(metric), frame.index[test].to_numpy(), labels)
