"""CES adapter: Kaggle kernel amtousch/a-suggested-training-submission-pipeline (E70).

flavours-of-physics: whether a decay is the signal tau -> 3 mu. The script's model
re-expressed as a scikit-learn Pipeline; the script is not executed. Line numbers are
those of original/a-suggested-training-submission-pipeline.py.

  select — the three columns the author trains on, LifeTime, FlightDistance and pt
           (line 48, used at lines 51, 103, 114).
  model  — GradientBoostingClassifier(n_estimators 40, learning_rate 0.01, subsample 0.7,
           min_samples_leaf 10, max_depth 7, random_state 11) (lines 49–50), refitted
           on the whole training table for the submission (lines 101–103, 161–163)
           and predicting the test probabilities (lines 112–114). The script writes
           no file: the write is commented out (line 145, "not saving here"); the
           prediction is computed, so this is the model (02.11 d).

Not carried over, since none of it changes the submitted prediction:
  - the 90/10 split (train_test_split random_state 0, lines 23–36) and the first fit
    on its 90 % (lines 156–157): the submission refits the same estimator on all rows;
  - the validation score, the truncated AUC of evaluation.py on rows with
    min_ANNmuon > 0.4 (lines 80–86, 160): min_ANNmuon is a training-only column that
    the frame drops (12.10/12); it only feeds the printed score;
  - the agreement and correlation checks (KS < 0.09 on check_agreement.csv, CvM <
    0.002 on check_correlation.csv, lines 55–77, 107–108, 158–159): they raise when
    the model fails them and otherwise leave it as it is; on our training part both
    pass in the E71 run of the original;
  - the submissions bookkeeping and the file of the submission (lines 118–150).

The author's model is seeded (random_state 11); here the run's model seed takes its
place.

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
ROC AUC, predictions are labels at the training part's class share (20.10/5).
"""

from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "amtousch/a-suggested-training-submission-pipeline"
COMPETITION = "flavours-of-physics"
TASK = "binary"
TARGET = "signal"
METRIC = "roc_auc"
MSS_COLUMNS = ("IPSig", "IP", "dira")  # 20.10/4; the model uses none of them
SPLIT_SEED = kaggle.SPLIT_SEED

VARIABLES = ["LifeTime", "FlightDistance", "pt"]


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    select = ColumnTransformer([("author", "passthrough", VARIABLES)], remainder="drop",
                               verbose_feature_names_out=False)
    model = GradientBoostingClassifier(n_estimators=40, learning_rate=0.01, subsample=0.7,
                                       min_samples_leaf=10, max_depth=7, random_state=11)
    return Pipeline([("select", select), ("model", model)])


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
