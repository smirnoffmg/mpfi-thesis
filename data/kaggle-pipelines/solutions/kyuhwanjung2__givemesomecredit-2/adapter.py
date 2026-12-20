"""CES adapter: Kaggle kernel kyuhwanjung2/givemesomecredit-2 (E70, 03.11.2026).

GiveMeSomeCredit: whether a borrower will be seriously delinquent within two years. The
notebook's model re-expressed as a scikit-learn Pipeline; the notebook is not executed.
Cell numbers are those of givemesomecredit-2.ipynb.

  fill  — every gap becomes 0 (cells 5 and 12: train.fillna(0), test2.fillna(0)); a
          constant, so fitting it on the training part changes nothing.
  model — XGBRegressor() with the library defaults on every column but the target,
          the row number "Unnamed: 0" included, as the author leaves it in
          (cells 13–16); a regressor on the 0/1 target, its prediction is the score.

Scores below 0 become 0 and above 1 become 1 before scoring (cell 21; the author's
row-wise assignment also zeroes Id, which he then rebuilds). The author's XGBRegressor
takes the library's default seed 0; here it takes the run's model seed.

Not carried over: printing and gap counts (cells 0–4, 10), plots (cells 6–9), the
random forest commented out in cell 14, and the submission file (cells 17–24).

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
ROC AUC, predictions are labels at the training part's class share (20.10/5).
"""

import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "kyuhwanjung2/givemesomecredit-2"
COMPETITION = "GiveMeSomeCredit"
TASK = "binary"
TARGET = "SeriousDlqin2yrs"
METRIC = "roc_auc"
MSS_COLUMNS = (  # 20.10/4
    "RevolvingUtilizationOfUnsecuredLines",
    "NumberOfTimes90DaysLate",
    "NumberOfTime30-59DaysPastDueNotWorse",
)
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    fill = SimpleImputer(strategy="constant", fill_value=0, keep_empty_features=True).set_output(transform="pandas")
    return Pipeline([("fill", fill), ("model", XGBRegressor(n_jobs=N_JOBS, random_state=0))])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    features = frame.drop(columns=[TARGET])
    pipeline.fit(features.loc[~test], frame.loc[~test, TARGET])
    scores = np.clip(pipeline.predict(features.loc[test]), 0, 1)
    metric = roc_auc_score(frame.loc[test, TARGET], scores)
    labels = kaggle.labels_at_share(scores, float(frame.loc[~test, TARGET].mean()))
    return RunResult(float(metric), frame.index[test].to_numpy(), labels)
