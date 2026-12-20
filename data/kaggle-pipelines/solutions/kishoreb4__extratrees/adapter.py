"""CES adapter: Kaggle kernel kishoreb4/extratrees (E70, 01.11.2026).

bnp-paribas-cardif-claims-management: whether a claim can be accelerated. The notebook's
single code cell (cell 0) re-expressed as a scikit-learn Pipeline; the notebook is not
executed. Line numbers are those of cell 0 of extratrees.ipynb.

  prepare — ID and the 31 listed columns (v8, v23, ..., v128) dropped (l. 13, 16); text
            columns coded by pd.factorize on the training rows in order of appearance,
            gaps -1, test values looked up in the training codes, unseen and gaps -1
            (l. 19–24); gaps of numeric columns filled with -999 (l. 25–34).
  model   — ExtraTreesClassifier(n_estimators 850, max_features 60, entropy,
            min_samples_split 4, max_depth 40, min_samples_leaf 2), fitted on every
            training row (l. 38–41); its probability of class 1 (l. 44).

The author pairs train and test columns by position (zip of iteritems); after the drops
both have the same columns, so a step fitted on the training columns does the same.
The author sets no random_state, so his runs differ from each other; here the run's model
seed. Threads: CES_N_JOBS (the author's n_jobs=-1; results do not depend on it).
Today's pandas reads text as str, not object; text columns are those that are not numeric,
which is the author's dtype == 'O' test on his pandas (20.10/7).

Not carried over: the submission file (l. 46).

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
ROC AUC, predictions are labels at the training part's class share (20.10/5).
"""

import os
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "kishoreb4/extratrees"
COMPETITION = "bnp-paribas-cardif-claims-management"
TASK = "binary"
TARGET = "target"
METRIC = "roc_auc"
MSS_COLUMNS = ("v22", "v50", "v56")  # 20.10/4
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))
DROPPED = ['ID', 'v8', 'v23', 'v25', 'v31', 'v36', 'v37', 'v46', 'v51', 'v53', 'v54', 'v63', 'v73', 'v75',
           'v79', 'v81', 'v82', 'v89', 'v92', 'v95', 'v105', 'v107', 'v108', 'v109', 'v110', 'v116', 'v117',
           'v118', 'v119', 'v123', 'v124', 'v128']


class AuthorPrepare(BaseEstimator, TransformerMixin):
    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorPrepare":
        kept = X.drop(columns=DROPPED)
        self.codes_ = {
            c: pd.factorize(kept[c])[1]
            for c in kept.columns
            if not pd.api.types.is_numeric_dtype(kept[c])
        }
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = X.drop(columns=DROPPED).copy()
        for column, uniques in self.codes_.items():
            out[column] = uniques.get_indexer(out[column])
        return out.fillna(-999)


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    model = ExtraTreesClassifier(n_estimators=850, max_features=60, criterion='entropy', min_samples_split=4,
                                 max_depth=40, min_samples_leaf=2, n_jobs=N_JOBS)
    return Pipeline([("prepare", AuthorPrepare()), ("model", model)])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    features = frame.drop(columns=[TARGET])
    pipeline.fit(features.loc[~test], frame.loc[~test, TARGET].to_numpy())
    probabilities = pipeline.predict_proba(features.loc[test])[:, 1]
    metric = roc_auc_score(frame.loc[test, TARGET], probabilities)
    labels = kaggle.labels_at_share(probabilities, float(frame.loc[~test, TARGET].mean()))
    return RunResult(float(metric), frame.index[test].to_numpy(), labels)
