"""CES adapter: Kaggle kernel alazark/allstateclaims (E70, 03.11.2026).

allstate-claims-severity: the loss of an insurance claim. The notebook's submitted model
re-expressed as a scikit-learn Pipeline; the notebook is not executed. Cell numbers are
those of allstateclaims.ipynb.

  encode — cat1–cat101 each coded by a LabelEncoder fitted on the unique values of the
           part being coded (cells 9–10: train and test are coded apart, so a category
           missing from one part shifts the codes of the other — kept), followed by
           cont1–cont14 (cells 4, 11). `pd.get_dummies` of cell 12 receives those integer
           codes and returns them unchanged (it expands text columns only), so cell 13's
           matrix is the same 101 codes and 14 continuous columns. Stateless: every part
           given to `transform` is coded on its own, as the author does.
  model  — RandomForestRegressor, 190 trees, random_state 50 (cell 20) on the training
           rows' loss; its predictions y_pred2 are the submission (cell 23).

Not carried over: listing ../input (cell 1), value counts and shape prints (cells 3, 4),
the correlation plot (5), the linear regressions on continuous, coded and "dummy"
features (7, 11, 13), SGDRegressor (15), DecisionTreeRegressor (16), the importance plot
(18) and GradientBoostingRegressor (21): their predictions are overwritten or never
written; the only submission (cell 23) is the forest's (21.10/1).

Seed: the author's random_state 50 becomes the run's model seed. The forest fits on CES_N_JOBS
threads and predicts on one, so that a repeat gives the same bits. Today's pandas and
scikit-learn (20.10/7): `.ix` label slices are `.loc`, strings are read as str columns,
which LabelEncoder codes the same way.

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
MAE (the competition's), predictions are losses.
"""

import os
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "alazark/allstateclaims"
COMPETITION = "allstate-claims-severity"
TASK = "regression"
TARGET = "loss"
METRIC = "mae"
MSS_COLUMNS = ("cat80", "cat79", "cat100")  # 20.10/4
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))

CAT_COLUMNS = [f"cat{i}" for i in range(1, 102)]
CONT_COLUMNS = [f"cont{i}" for i in range(1, 15)]


class AuthorEncode(BaseEstimator, TransformerMixin):
    """Cells 9–13 on the part given: its own label codes for cat1–cat101, then cont1–cont14."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorEncode":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        cat = X.loc[:, CAT_COLUMNS].copy()
        for col in cat.columns:
            le = LabelEncoder()
            le.fit(cat[col].unique())
            cat[col] = le.transform(cat[col])
        return cat.join(X.loc[:, CONT_COLUMNS])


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
        ("encode", AuthorEncode()),
        ("model", RandomForestRegressor(n_estimators=190, random_state=50, n_jobs=N_JOBS)),
    ])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    train, held = frame.loc[~test], frame.loc[test]
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    pipeline.fit(train.drop(columns=[TARGET]), train[TARGET].to_numpy())
    # Threads add tree predictions in any order (last-bit differences); one thread repeats.
    pipeline.set_params(model__n_jobs=1)
    predicted = pipeline.predict(held.drop(columns=[TARGET]))
    metric = float(mean_absolute_error(held[TARGET], predicted))
    return RunResult(metric, held.index.to_numpy(), predicted)
