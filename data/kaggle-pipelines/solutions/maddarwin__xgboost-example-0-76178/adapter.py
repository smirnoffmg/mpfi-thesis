"""CES adapter: Kaggle kernel maddarwin/xgboost-example-0-76178 (E70, 01.11.2026).

springleaf-marketing-response: whether a customer responds to a mailing. The author's
script (Python 2) re-expressed as a scikit-learn Pipeline; the script is not executed.
Line numbers are those of original/xgboost-example-0-76178.py.

  encode   — features are the columns between ID and the target (line 11); every text
             column gets LabelEncoder codes fitted on the values of train and test
             together (lines 14–20), a gap being a value of its own; the remaining gaps
             become -1 (lines 24–25). Like the author's train/test pair, the encoder is
             fitted on every row at once: the training part and the holdout, without
             the target.
  model    — 40000 rows drawn from the training part (`DataFrame.sample`, line 30), then
             xgb.train with max_depth 2, eta 1, binary:logistic, eval_metric auc,
             20 rounds (lines 34–40), on the bare matrix of the features.

The draw of line 30 has no seed in the script; here it takes `random_state` (the model
seed). The booster has no subsampling, so the draw is the only random step. The
author predicts the test set in batches (lines 44–47) to save memory; one call gives
the same probabilities. Line 40 calls `xgboost.train` with the module imported as `xgb`
(line 1), a NameError as written; the call is carried over as `xgb.train`. Not carried over: prints, gc.collect, the submission file.

Behaviour on today's libraries (20.10/7), the same as the E71 check gives the original:
text columns are object columns, as pandas read them in 2015; LabelEncoder puts the gap
after the text values (Python 2 sorted it first), which renames codes only; xgboost 3
builds trees with `hist` (the author's version used `exact`).

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
ROC AUC, predictions are labels at the training part's class share (20.10/5). The script
prints no validation metric.

Data: the competition's training frame as check-data built it (E65), cached as
<data_dir>/frame.parquet on first load (the same frame as the other springleaf adapter).
"""

import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "maddarwin/xgboost-example-0-76178"
COMPETITION = "springleaf-marketing-response"
TASK = "binary"
TARGET = "target"
METRIC = "roc_auc"
MSS_COLUMNS = ("VAR_1082", "VAR_1180", "VAR_1081")  # 20.10/4
# The booster's settings live in a dict inside the wrapper; mpfi moves them by name (PPS).
MODEL_PARAMS = ("max_depth", "num_round")
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))


def _is_text(column: pd.Series) -> bool:
    return column.dtype == object or pd.api.types.is_string_dtype(column)


class AuthorEncode(BaseEstimator, TransformerMixin):
    """Lines 11–25: label codes for text columns over all rows given, gaps as -1."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorEncode":
        features = X.drop(columns=["ID"], errors="ignore")
        self.features_ = list(features.columns)
        self.encoders_ = {
            c: LabelEncoder().fit(features[c].astype(object).to_numpy())
            for c in self.features_
            if _is_text(features[c])
        }
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = X[self.features_].copy()
        for column, encoder in self.encoders_.items():
            out[column] = encoder.transform(out[column].astype(object).to_numpy()).astype(int)
        return out.fillna(-1)


class SampledBooster(ClassifierMixin, BaseEstimator):
    """Lines 30–40: a draw of n_rows training rows, then the author's xgb.train call."""

    def __init__(self, n_rows: int = 40000, max_depth: int = 2, eta: float = 1.0,
                 num_round: int = 20, random_state: int = 0) -> None:
        self.n_rows = n_rows
        self.max_depth = max_depth
        self.eta = eta
        self.num_round = num_round
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y: Any) -> "SampledBooster":
        y = pd.Series(np.asarray(y), index=X.index)
        self.classes_ = np.unique(y)
        drawn = X.sample(n=self.n_rows, random_state=self.random_state)
        params = {"max_depth": self.max_depth, "eta": self.eta, "objective": "binary:logistic",
                  "eval_metric": "auc", "nthread": N_JOBS}
        dtrain = xgb.DMatrix(drawn.values, label=y.loc[drawn.index].values)
        self.booster_ = xgb.train(params, dtrain, self.num_round)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        positive = self.booster_.predict(xgb.DMatrix(np.asarray(X.values)))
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
    return Pipeline([("encode", AuthorEncode()), ("model", SampledBooster())])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    train, held = frame.loc[~test], frame.loc[test]
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    prepare, model = pipeline[:-1], pipeline.steps[-1][1]
    features = prepare.fit_transform(pd.concat([train, held]).drop(columns=[TARGET]))
    fit_rows, held_rows = features.iloc[:len(train)], features.iloc[len(train):]
    # Positions, not frame labels, as the author's freshly read train.csv has.
    fit_rows = fit_rows.reset_index(drop=True)
    model.fit(fit_rows, train[TARGET].to_numpy())
    probabilities = model.predict_proba(held_rows)[:, 1]
    metric = roc_auc_score(held[TARGET], probabilities)
    labels = kaggle.labels_at_share(probabilities, float(train[TARGET].mean()))
    return RunResult(float(metric), held.index.to_numpy(), labels)
