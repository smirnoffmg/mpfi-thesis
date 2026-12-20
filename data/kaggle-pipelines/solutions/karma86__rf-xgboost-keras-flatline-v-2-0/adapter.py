"""CES adapter: Kaggle kernel karma86/rf-xgboost-keras-flatline-v-2-0 (E70, 03.11.2026).

flavours-of-physics: whether a decay is the signal τ → μμμ. Despite its title the script
fits one model, an SVC; it is re-expressed as a scikit-learn Pipeline and not executed.
Line numbers are those of rf-xgboost-keras-flatline-v-2-0.py.

  features — every column of training.csv but id, min_ANNmuon, production, mass and
             signal (lines 23–30), SPDhits included, in the order of the table; the
             competition's frame has no production, mass and min_ANNmuon (12.10/12).
  shuffle  — the training rows in the order of np.random.shuffle with seed 123 (lines
             53–56: X and y are shuffled apart with the same seed, so the rows keep
             their labels); here a permutation by the model seed, the author's being 123.
  scale    — MinMaxScaler fitted on the rows it scales (lines 42–46): on the training
             rows when fitting (line 61), and anew on the test rows alone when predicting
             (lines 79–80), as the author scales test.csv by its own minimum and maximum.
  model    — SVC() with the library's defaults, fitted on every training row (lines
             83–85); its labels are the prediction (line 82).

Not carried over, as nothing reaches the model from them: the split of lines 67
(X_train, X_eval are never used) and the PCA of lines 69–74 (train_data is never used);
the imports of keras np_utils and of commented-out models; the prints. The submission
(lines 86–89) names an undefined test_probs and fails after the prediction; the E71 run
of the original writes `predict` there (02.11 (e)), which is what the adapter returns.

Version drift (20.10/7): SVC()'s default gamma is 'scale' since scikit-learn 0.22; the
author's 2015 library used 'auto'. The adapter and the E71 original both run today's
default. SVC with probability=False draws no random numbers, so the model seed acts
only through the row order of the shuffle.

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
ROC AUC of the predicted labels (the model gives no scores), predictions are labels at
the training part's class share (20.10/5).

Data: the competition's training frame as check-data built it (E65), cached as
<data_dir>/frame.parquet on first load.
"""

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler
from sklearn.svm import SVC

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "karma86/rf-xgboost-keras-flatline-v-2-0"
COMPETITION = "flavours-of-physics"
TASK = "binary"
TARGET = "signal"
METRIC = "roc_auc"
MSS_COLUMNS = ("IPSig", "IP", "dira")  # 20.10/4
SPLIT_SEED = kaggle.SPLIT_SEED
AUTHOR_SEED = 123

FILTER_OUT = ("id", "min_ANNmuon", "production", "mass", "signal")


class AuthorFeatures(BaseEstimator, TransformerMixin):
    """Lines 23–30: the table without id, min_ANNmuon, production, mass and signal."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorFeatures":
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        return np.array(X[[c for c in X.columns if c not in FILTER_OUT]].values)


class OwnMinMax(BaseEstimator, TransformerMixin):
    """Lines 42–46: a new MinMaxScaler on whatever rows come, training or test."""

    def fit(self, X: np.ndarray, y: Any = None) -> "OwnMinMax":
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        return MinMaxScaler().fit_transform(X)


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    return Pipeline([("features", AuthorFeatures()), ("scale", OwnMinMax()), ("model", SVC())])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    train = frame.loc[~test]
    order = np.random.RandomState(model_seed).permutation(len(train))
    train = train.iloc[order]
    pipeline.fit(train.drop(columns=[TARGET]), train[TARGET].to_numpy())
    predicted = pipeline.predict(frame.loc[test].drop(columns=[TARGET]))
    metric = roc_auc_score(frame.loc[test, TARGET], predicted)
    labels = kaggle.labels_at_share(predicted, float(frame.loc[~test, TARGET].mean()))
    return RunResult(float(metric), frame.index[test].to_numpy(), labels)
