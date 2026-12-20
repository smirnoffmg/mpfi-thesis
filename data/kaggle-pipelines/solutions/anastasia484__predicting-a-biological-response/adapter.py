"""CES adapter: Kaggle kernel anastasia484/predicting-a-biological-response (E70, 01.11.2026).

bioresponse: whether a molecule elicits a biological response. The script's one model —
a PCA and a random forest in a Pipeline, chosen by a grid search over a single
combination — re-expressed as a scikit-learn Pipeline; the script is not executed. Line
numbers are those of predicting-a-biological-response.py.

  data  — every descriptor as is, Activity the target (lines 26–31).
  split — train_test_split of the training rows, 80 % / 20 %, random_state 1 (line 33);
          the model is fitted on the 80 % only, as the author's is. The split keeps the
          author's seed; the run's model seed replaces the model's seeds.
  pca   — PCA(n_components 100) (lines 35, 44), the author's svd_solver default.
  model — RandomForestClassifier(n_estimators 400, max_depth 20, random_state 1)
          (lines 36, 45–46): the grid of lines 43–47 has one combination, so the
          GridSearchCV refit (line 50) is that pipeline fitted on the 80 %.

The author gives the PCA no random_state. On these data (about 2400 rows, 1776 columns,
100 components) scikit-learn's "auto" resolves to the randomized solver, which draws its
start from numpy's global generator, unseeded in the script; here the run's model seed
seeds it, like every other random_state of the pipeline.

Not carried over: the grid search's five-fold cross-validation (line 50), whose only
output is the printed best_score_ — with one candidate it chooses nothing; the
training and validation log loss, error rates, confusion matrices and reports
(lines 54–80), printouts that do not feed the submission. The author submits
predict_proba[:, 0], the probability of Activity 0 (line 84), under the column
PredictedProbability, which the competition reads as that of Activity 1; here the
probability of Activity 1 is kept for the metric, the model is the same.

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
ROC AUC, predictions are labels at the training part's class share (20.10/5).
"""

from pathlib import Path

import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "anastasia484/predicting-a-biological-response"
COMPETITION = "bioresponse"
TASK = "binary"
TARGET = "Activity"
METRIC = "roc_auc"
MSS_COLUMNS = ("D27", "D15", "D19")  # 20.10/4
SPLIT_SEED = kaggle.SPLIT_SEED

AUTHOR_SEED = 1
TRAIN_SIZE, VALID_SIZE = 0.8, 0.2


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
        ("pca", PCA(n_components=100)),
        ("model", RandomForestClassifier(n_estimators=400, max_depth=20, random_state=AUTHOR_SEED)),
    ])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    features = frame.drop(columns=[TARGET])
    x_train, _, y_train, _ = train_test_split(
        features.loc[~test], frame.loc[~test, TARGET],
        train_size=TRAIN_SIZE, test_size=VALID_SIZE, random_state=AUTHOR_SEED,
    )
    pipeline.fit(x_train, y_train)
    probabilities = pipeline.predict_proba(features.loc[test])[:, 1]
    metric = roc_auc_score(frame.loc[test, TARGET], probabilities)
    labels = kaggle.labels_at_share(probabilities, float(frame.loc[~test, TARGET].mean()))
    return RunResult(float(metric), frame.index[test].to_numpy(), labels)
