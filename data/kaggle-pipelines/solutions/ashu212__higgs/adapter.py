"""CES adapter: Kaggle kernel ashu212/higgs (E70).

higgs-boson: whether an event is a Higgs boson decay (signal, Label "s") or background.
The notebook's model re-expressed as a scikit-learn Pipeline; the notebook is not
executed. Cell numbers are those of higgs.ipynb.

  rows     — the author's two splits, kept: a third of the rows set aside as df_val
             (cell 6, train_test_split test_size 0.33, random_state 42), then a fifth of
             the rest as X_test (cell 7, test_size 0.2, random_state 42); the model is
             fitted on the remaining X_train, about 54 % of the training part. Done in
             `run` on the training part of the shared split, in the frame's row order,
             as the original does on train_part.csv.
  columns  — EventId dropped (cell 4); Weight is not in the frame (a train-only column,
             12.10/12), the author drops it in the same cell.
  model    — a soft VotingClassifier of LogisticRegression, RandomForestClassifier and
             LGBMClassifier, all with default settings (cell 8).

The author seeds only the splits; RandomForestClassifier and LGBMClassifier are
unseeded. Here both take the run's model seed through random_state, and the E71
original gets the same seed in the same two constructors (original-env/patches.md).

The labels "s"/"b" are coded 1/0 in the frame, so that a label at the class share
(20.10/5) is defined; the vote's probability columns keep the same order (b < s, 0 < 1).

Not carried over: printing the data (cells 2, 3, 5, 10, 14, 16, 18, 20), the accuracy on
X_test and on df_val and the confusion matrices, sensitivity and specificity (cells 8
after the fit, 11, 12), the pickle round trip (cell 9 is markdown, so cell 17 loads a
file that was never written), the test file and the submission (cells 13–24). The
notebook is broken as published: cell 8 plots with an undefined tick_marks after the
fit, and cell 17 calls pickle that is never imported.

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
ROC AUC (the competition's AMS needs Weight, which is not a feature; the author prints
accuracy at 0.5), predictions are labels at the training part's class share (20.10/5).

Data: the competition's training frame as check-data built it (E65), Label coded 1/0,
cached as <data_dir>/frame.parquet on first load.
"""

import os
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "ashu212/higgs"
COMPETITION = "higgs-boson"
TASK = "binary"
TARGET = "Label"
METRIC = "roc_auc"
MSS_COLUMNS = ("DER_mass_MMC", "DER_mass_transverse_met_lep", "DER_mass_vis")  # 20.10/4
SPLIT_SEED = kaggle.SPLIT_SEED
AUTHOR_SPLIT_SEED = 42

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    frame[TARGET] = (frame[TARGET] == "s").astype(int)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    vote = VotingClassifier(
        estimators=[
            ("logistic", LogisticRegression()),
            ("random_forest", RandomForestClassifier()),
            ("lgbm", LGBMClassifier(n_jobs=N_JOBS, verbose=-1)),
        ],
        voting="soft",
    )
    columns = ColumnTransformer([("drop", "drop", ["EventId"])], remainder="passthrough",
                                verbose_feature_names_out=False)
    return Pipeline([("columns", columns.set_output(transform="pandas")), ("model", vote)])


def author_rows(train: pd.DataFrame) -> pd.DataFrame:
    """Cells 6–7: the rows the author's model is fitted on."""
    df, _ = train_test_split(train, test_size=0.33, random_state=AUTHOR_SPLIT_SEED)
    fit_rows, _ = train_test_split(df, test_size=0.2, random_state=AUTHOR_SPLIT_SEED)
    return fit_rows


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    fit_rows = author_rows(frame.loc[~test])
    pipeline.fit(fit_rows.drop(columns=[TARGET]), fit_rows[TARGET])
    probabilities = pipeline.predict_proba(frame.loc[test].drop(columns=[TARGET]))[:, 1]
    metric = roc_auc_score(frame.loc[test, TARGET], probabilities)
    labels = kaggle.labels_at_share(probabilities, float(frame.loc[~test, TARGET].mean()))
    return RunResult(float(metric), frame.index[test].to_numpy(), np.asarray(labels))
