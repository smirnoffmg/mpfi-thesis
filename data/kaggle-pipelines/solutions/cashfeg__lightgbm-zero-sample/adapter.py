"""CES adapter: Kaggle kernel cashfeg/lightgbm-zero-sample (E70, 05.11.2026).

bnp-paribas-cardif-claims-management: whether a claim can be accelerated. The notebook's
model re-expressed as a scikit-learn Pipeline; the notebook is not executed. Cell numbers
are those of lightgbm-zero-sample.ipynb.

  encode — ID and target dropped; every text column (dtype object, cell 8) label coded
           by a LabelEncoder fitted on the training and test rows together (cells 6,
           10); a gap is a category of its own, as LabelEncoder sorts it.
  model  — LightGBM with the library's defaults and objective binary (cell 15), 100
           rounds, the text columns declared categorical (cell 16), trained on 80 % of
           the training rows: train_test_split with test_size 0.2 (cell 13). The other
           20 % only feed the evaluation log of cell 16 (no early stopping), so they
           change nothing in the model. The booster predicts the test rows with all
           its rounds (cell 19).

The author's split is unseeded: here the run's model seed (01.11 a). LightGBM's default
seeds are replaced by the run's model seed. Today's pandas reads text as its string
dtype, which the author's dtype == 'O' test does not catch; text columns are taken as
object columns, as the author's pandas read them (20.10/7).
LightGBM 4 takes the categorical columns on the training Dataset instead of train() (20.10/7).
Not carried over: the displays of cells 2–4, 7, 9, 11 and the submission file (cell 20).

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
ROC AUC, predictions are labels at the training part's class share (20.10/5).
"""

import os
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "cashfeg/lightgbm-zero-sample"
COMPETITION = "bnp-paribas-cardif-claims-management"
TASK = "binary"
TARGET = "target"
METRIC = "roc_auc"
MSS_COLUMNS = ("v22", "v50", "v56")  # 20.10/4
# The LightGBM settings live inside the wrapper; mpfi moves them by name (PPS).
MODEL_PARAMS = ("num_leaves", "min_child_samples")
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))


def _text_columns(X: pd.DataFrame) -> list[str]:
    return [c for c in X.columns if X[c].dtype == object or pd.api.types.is_string_dtype(X[c])]


class LabelCodes(BaseEstimator, TransformerMixin):
    """Cells 8 and 10: one LabelEncoder per text column, over the rows it is fitted on."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "LabelCodes":
        self.encoders_ = {
            c: LabelEncoder().fit(X[c].astype(object)) for c in _text_columns(X)
        }
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = X.drop(columns=["ID"], errors="ignore").copy()
        for column, encoder in self.encoders_.items():
            out[column] = encoder.transform(out[column].astype(object))
        return out


class SplitLightGBM(ClassifierMixin, BaseEstimator):
    """Cells 13–16: lgb.train with default settings on 80 % of the rows it is given."""

    def __init__(self, categorical_feature: tuple[str, ...] = (), random_state: int = 0,
                 num_leaves: int = 31, min_child_samples: int = 20) -> None:
        self.categorical_feature = categorical_feature
        self.random_state = random_state
        self.num_leaves = num_leaves
        self.min_child_samples = min_child_samples

    def fit(self, X: pd.DataFrame, y: Any) -> "SplitLightGBM":
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        train_x, valid_x, train_y, valid_y = train_test_split(
            X, y, test_size=0.2, random_state=self.random_state
        )
        # LightGBM 4 takes the categorical columns on the Dataset, not in train() (20.10/7).
        dtrain = lgb.Dataset(train_x, train_y, free_raw_data=False,
                             categorical_feature=list(self.categorical_feature))
        dvalid = lgb.Dataset(valid_x, valid_y, free_raw_data=False)
        # num_leaves and min_child_samples are the library's defaults, which the author leaves unset.
        params = {"objective": "binary", "seed": self.random_state, "num_threads": N_JOBS,
                  "num_leaves": self.num_leaves, "min_child_samples": self.min_child_samples}
        self.booster_ = lgb.train(params, dtrain, valid_sets=[dtrain, dvalid])
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        positive = self.booster_.predict(X)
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
    return Pipeline([("encode", LabelCodes()), ("model", SplitLightGBM())])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    train, held = frame.loc[~test], frame.loc[test]
    encode, model = pipeline[:-1], pipeline.steps[-1][1]
    # The author codes the training and test rows together (cells 6, 10): training part first.
    features = encode.fit_transform(pd.concat([train, held]).drop(columns=[TARGET]))
    model.set_params(categorical_feature=tuple(_text_columns(frame.drop(columns=[TARGET]))))
    model.fit(features.iloc[:len(train)], train[TARGET].to_numpy())
    probabilities = model.predict_proba(features.iloc[len(train):])[:, 1]
    metric = roc_auc_score(held[TARGET], probabilities)
    labels = kaggle.labels_at_share(probabilities, float(train[TARGET].mean()))
    return RunResult(float(metric), held.index.to_numpy(), labels)
