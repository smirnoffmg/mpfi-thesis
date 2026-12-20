"""CES adapter: Kaggle kernel ludi666/lr-regression (E70, 01.11.2026).

bioresponse: whether a molecule elicits a biological response. The notebook fits one
logistic regression and submits its probabilities; that model is re-expressed here, the
notebook is not executed. Cell numbers are those of lr-regression.ipynb.

  frame — every column of train.csv after the first (Activity), that is the raw
          descriptors D1–D1776, the target Activity (cell 1); the holdout gets all its
          columns, as the author's test.csv (cell 1).
  model — LogisticRegression() with the library's defaults, fitted on the training rows
          (cell 2); its predict_proba[:, 1] is the submission's PredictedProbability.

The author writes LogisticRegression() without arguments; his scikit-learn version is
not recorded, and before 0.22 the default solver was liblinear. Both the adapter and the
E71 run of the original take today's defaults (lbfgs, 100 iterations, which stop before
convergence on these rows with a ConvergenceWarning) (20.10/7). lbfgs draws nothing at
random, so the model seed changes nothing.

Not carried over: the prints, the MoleculeId column and the submission file (cell 2),
and the empty cells 3–6.

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
ROC AUC, predictions are labels at the training part's class share (20.10/5).
"""

from pathlib import Path

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "ludi666/lr-regression"
COMPETITION = "bioresponse"
TASK = "binary"
TARGET = "Activity"
METRIC = "roc_auc"
MSS_COLUMNS = ("D27", "D15", "D19")  # 20.10/4
SPLIT_SEED = kaggle.SPLIT_SEED


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    return Pipeline([("model", LogisticRegression())])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    features = frame.drop(columns=[TARGET])
    pipeline.fit(features.loc[~test], frame.loc[~test, TARGET])
    probabilities = pipeline.predict_proba(features.loc[test])[:, 1]
    metric = roc_auc_score(frame.loc[test, TARGET], probabilities)
    labels = kaggle.labels_at_share(probabilities, float(frame.loc[~test, TARGET].mean()))
    return RunResult(float(metric), frame.index[test].to_numpy(), labels)
