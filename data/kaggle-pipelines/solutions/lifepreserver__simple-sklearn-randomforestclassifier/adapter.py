"""CES adapter: Kaggle kernel lifepreserver/simple-sklearn-randomforestclassifier (E70, 06.11.2026).

prudential-life-insurance-assessment: the risk class (1–8) of a life insurance applicant.
The author's script re-expressed as a scikit-learn Pipeline; the script is not executed.
Line numbers are those of simple-sklearn-randomforestclassifier.py.

  treat   — do_treatment (lines 15–20): every object column (Product_Info_2, the one text
            column; pandas 3 reads it as str, here turned back into object as the author's
            pandas read it) replaced by a hash of its text, then every gap filled with -1.
            The author calls Python's hash(), which is salted per process (PYTHONHASHSEED),
            so the codes and their order change from run to run; here and in both patches
            files of the original a fixed hash stands in for it (blake2b, 8 bytes, signed;
            01.11 a). Row-wise, fitting nothing: the author treats train and test apart,
            and so does this step.
  columns — features = train.columns.difference([target]) (line 26): every column but the
            target, Id included, in sorted order, as Index.difference returns them.
  model   — RandomForestClassifier(200 trees, max_features 'sqrt', max_depth None)
            (lines 28–31); the author sets no seed (01.11 a: here the run's model seed) and
            n_jobs -1 (here CES_N_JOBS for the fit; forests predict on one thread,
            ces_runner.adapter.predict_forests_on_one_thread); verbose dropped (prints only).

Not carried over: the submission file (lines 39–43); its labels are the predictions here.

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
quadratic weighted kappa (the competition's), predictions are the classes.
"""

import hashlib
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import cohen_kappa_score
from sklearn.pipeline import Pipeline

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "lifepreserver/simple-sklearn-randomforestclassifier"
COMPETITION = "prudential-life-insurance-assessment"
TASK = "ordinal"
TARGET = "Response"
METRIC = "quadratic_kappa"
MSS_COLUMNS = ("BMI", "Wt", "Medical_History_15")  # 20.10/4
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))


def stable_hash(text: str) -> int:
    return int.from_bytes(hashlib.blake2b(text.encode(), digest_size=8).digest(), "little", signed=True)


class Treatment(BaseEstimator, TransformerMixin):
    """do_treatment (lines 15–20) on whatever rows it is given."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "Treatment":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.astype({c: object for c in X.columns if pd.api.types.is_string_dtype(X[c])})
        for col in df:
            if df[col].dtype == np.dtype("O"):
                df[col] = df[col].apply(lambda x: stable_hash(str(x)))
        return df.fillna(-1)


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
        ("treat", Treatment()),
        ("model", RandomForestClassifier(n_estimators=200, max_features="sqrt", max_depth=None,
                                         random_state=0, n_jobs=N_JOBS)),
    ])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    features = frame[frame.columns.difference([TARGET])]
    pipeline.fit(features.loc[~test], frame.loc[~test, TARGET])
    predicted = pipeline.predict(features.loc[test])
    metric = cohen_kappa_score(frame.loc[test, TARGET], predicted, weights="quadratic")
    return RunResult(float(metric), frame.index[test].to_numpy(), predicted)
