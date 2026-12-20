"""CES adapter: Kaggle kernel yuhaichina/extratreesclassifier-score-0-45911 (E70, 01.11.2026).

bnp-paribas-cardif-claims-management: whether a claim can be accelerated. The kernel's
script re-expressed as a scikit-learn Pipeline; the script itself is not executed. Line
numbers are those of extratreesclassifier-score-0-45911.py.

  prepare — ID and target dropped (l. 10–15); every text column coded by pd.factorize
            on the training rows, the holdout through the same codes, gaps and unseen
            values -1; gaps in numeric columns -9999 (l. 17–36).
  model   — ExtraTreesClassifier (700 trees, max_features 50, entropy, min_samples_split 5,
            max_depth 50, min_samples_leaf 5), fitted on all training rows (l. 38–41);
            the positive-class probability is the score (l. 44).

The author sets no random_state, so the forest is unseeded; here it gets the run's model
seed (decision of 01.11, a). The author's n_jobs is the default 1; here CES_N_JOBS, which
does not change a seeded forest. Not carried over: imports never used (csv,
DecisionTreeClassifier, ensemble; l. 3–6), progress prints, the submission file (l. 47).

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

NAME = "yuhaichina/extratreesclassifier-score-0-45911"
COMPETITION = "bnp-paribas-cardif-claims-management"
TASK = "binary"
TARGET = "target"
METRIC = "roc_auc"
MSS_COLUMNS = ("v22", "v50", "v56")  # 20.10/4
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))


class AuthorPrepare(BaseEstimator, TransformerMixin):
    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorPrepare":
        kept = X.drop(columns=['ID'])
        self.codes_ = {
            c: pd.factorize(kept[c])[1]
            for c in kept.columns
            if not pd.api.types.is_numeric_dtype(kept[c])
        }
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = X.drop(columns=['ID']).copy()
        for column, uniques in self.codes_.items():
            out[column] = uniques.get_indexer(out[column])
        return out.fillna(-9999)


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    model = ExtraTreesClassifier(n_estimators=700, max_features=50, criterion='entropy', min_samples_split=5,
                                 max_depth=50, min_samples_leaf=5, n_jobs=N_JOBS)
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
