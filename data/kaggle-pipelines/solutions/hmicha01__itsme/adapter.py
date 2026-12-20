"""CES adapter: Kaggle kernel hmicha01/itsme (E70, 04.11.2026).

bnp-paribas-cardif-claims-management: whether a claim can be accelerated. The kernel's
script re-expressed as a scikit-learn Pipeline; the script itself is not executed. Line
numbers are those of itsme.py.

  letters — each of the 19 text columns becomes the sum of its letters' positions in the
            alphabet (a = 1, case ignored), gaps stay gaps (`converter`, l. 30–37, 54–92).
  impute  — gaps take column means, and the means are those of the test rows: the author
            fits the Imputer on train, fits it again on test and fills both with it
            (l. 94–98). Here the means come from the holdout rows (`first_part` onwards)
            and fill the training part and the holdout alike.
  scale   — StandardScaler fitted on the training rows (l. 102–105).
  select  — SelectFromModel over LinearSVC(C=0.25, hinge, l2, dual) fitted on the
            training rows, default threshold (the mean |coef|, l. 113–116).
  model   — RandomForestClassifier(200 trees, max_features None, min_samples_leaf 2,
            max_depth 30), its class-1 probability is the submission (l. 132–135).

The author seeds neither LinearSVC (its dual solver shuffles) nor the forest; here both
take the run's model seed (01.11 a). Not carried over: the commented-out SGD and SVC
models and log loss (l. 120–130, 136, 143–144), prints, the submission file.

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
ROC AUC, predictions are labels at the training part's class share (20.10/5).
"""

import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectFromModel
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "hmicha01/itsme"
COMPETITION = "bnp-paribas-cardif-claims-management"
TASK = "binary"
TARGET = "target"
METRIC = "roc_auc"
MSS_COLUMNS = ("v22", "v50", "v56")  # 20.10/4
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))
TEXT_COLS = ['v3', 'v22', 'v24', 'v30', 'v31', 'v47', 'v52', 'v56', 'v66', 'v71', 'v74', 'v75',
             'v79', 'v91', 'v107', 'v110', 'v112', 'v113', 'v125']


def converter(wd: Any) -> Any:
    if wd == wd:  # catch NaN
        total = 0
        for ch in wd:
            total += ord(ch.lower()) - ord('a') + 1
        return total
    return wd


class LetterSums(BaseEstimator, TransformerMixin):
    def fit(self, X: pd.DataFrame, y: Any = None) -> "LetterSums":
        return self

    def __sklearn_is_fitted__(self) -> bool:
        return True

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = X.drop(columns=['ID'], errors='ignore').copy()
        for column in TEXT_COLS:
            out[column] = out[column].apply(converter).astype(float)
        return out


class HoldoutMeanImputer(BaseEstimator, TransformerMixin):
    """The author's Imputer, refitted on the test rows: rows from `first_part` on."""

    def __init__(self, first_part: int = 0) -> None:
        self.first_part = first_part

    def fit(self, X: pd.DataFrame, y: Any = None) -> "HoldoutMeanImputer":
        self.imputer_ = SimpleImputer(strategy='mean').fit(X.iloc[self.first_part:])
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        return self.imputer_.transform(X)


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    return Pipeline([
        ("letters", LetterSums()),
        ("impute", HoldoutMeanImputer()),
        ("scale", StandardScaler()),
        ("select", SelectFromModel(LinearSVC(C=0.25, loss='hinge', penalty='l2', dual=True))),
        ("model", RandomForestClassifier(n_estimators=200, max_features=None, min_samples_leaf=2,
                                         max_depth=30, n_jobs=N_JOBS)),
    ])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    train, held = frame.loc[~test], frame.loc[test]
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    if "impute" in pipeline.named_steps:
        pipeline.set_params(impute__first_part=len(train))
    # The imputer sees every row at once (training part first) to take the holdout's means.
    cut = list(pipeline.named_steps).index("impute") + 1 if "impute" in pipeline.named_steps else 0
    prepare, rest = pipeline[:cut], pipeline[cut:]
    rows = pd.concat([train, held]).drop(columns=[TARGET])
    features = np.asarray(prepare.fit_transform(rows) if cut else rows)
    rest.fit(features[:len(train)], train[TARGET].to_numpy())
    probabilities = rest.predict_proba(features[len(train):])[:, 1]
    metric = roc_auc_score(held[TARGET], probabilities)
    labels = kaggle.labels_at_share(probabilities, float(train[TARGET].mean()))
    return RunResult(float(metric), held.index.to_numpy(), labels)
