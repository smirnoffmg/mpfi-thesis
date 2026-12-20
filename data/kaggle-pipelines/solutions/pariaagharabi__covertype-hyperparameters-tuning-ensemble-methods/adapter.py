"""CES adapter: Kaggle kernel pariaagharabi/covertype-hyperparameters-tuning-ensemble-methods (E70, 05.11.2026).

forest-cover-type-prediction: the tree cover of a 30 m cell. The notebook's submitted model
re-expressed as a scikit-learn Pipeline; the notebook is not executed. Cell numbers are those
of covertype-hyperparameters-tuning-ensemble-methods.ipynb.

  drop   — Id is dropped, the other 54 columns kept in the table's order (cell 70; the train
           and test tables are concatenated only to drop Id and Cover_Type and are split back
           unchanged, cells 70 and 79).
  split  — train_test_split(test_size 0.2, random_state 42) of the training rows (cell 87);
           the model is fitted on the 80 %, the rest only feeds the author's printed scores.
  scale  — RobustScaler fitted on those 80 % and applied to the test rows (cell 90).
  model  — VotingClassifier, hard voting (the default), of
           RandomForestClassifier(criterion gini, n_estimators 400, min_samples_leaf 1,
           min_samples_split 2, random_state 42) (cell 168) and
           KNeighborsClassifier(leaf_size 1, n_neighbors 1, p 1) (cell 116),
           fitted on the 80 % (cell 185); its predict on the test rows is the submission
           (cell 188).

Not transferred: the EDA and plots (cells 9–68), the baselines, cross-validation and grid
searches of logistic regression, KNN, SVC (twice), the decision tree and the forest (cells
92–167), the feature importances and learning curves (cells 173–181), the train-score table
(cell 183) and the RMSE of the vote on the author's 20 % (cell 185): they print, and nothing
they find reaches the vote, whose hyperparameters the author typed in by hand (cells 116, 168).

The forest's random_state 42 is the author's; here the run's model seed replaces it. The split's
random_state 42 stays fixed. KNN with one neighbour has no seed. The forest fits on CES_N_JOBS
threads and predicts on one (ces_runner.adapter.predict_forests_on_one_thread).

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric accuracy
(the competition's), predictions are the classes.
"""

import os
from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, RobustScaler

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "pariaagharabi/covertype-hyperparameters-tuning-ensemble-methods"
COMPETITION = "forest-cover-type-prediction"
TASK = "multiclass"
TARGET = "Cover_Type"
METRIC = "accuracy"
MSS_COLUMNS = ("Elevation", "Horizontal_Distance_To_Roadways", "Horizontal_Distance_To_Fire_Points")  # 20.10/4
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))


def drop_id(X: pd.DataFrame) -> pd.DataFrame:
    return X.drop(columns=["Id"])


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    forest = RandomForestClassifier(criterion="gini", n_estimators=400, min_samples_leaf=1, min_samples_split=2,
                                    random_state=42, n_jobs=N_JOBS)
    knn = KNeighborsClassifier(leaf_size=1, n_neighbors=1, p=1)
    return Pipeline([("drop", FunctionTransformer(drop_id)), ("scale", RobustScaler()),
                     ("model", VotingClassifier([("Random Forest", forest), ("KNN Classifier", knn)]))])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    X, y = frame.loc[~test].drop(columns=[TARGET]), frame.loc[~test, TARGET].to_numpy()
    x_train, _, y_train, _ = train_test_split(X, y, test_size=0.2, random_state=42)
    pipeline.fit(x_train, y_train)
    predicted = pipeline.predict(frame.loc[test].drop(columns=[TARGET]))
    return RunResult(float(accuracy_score(frame.loc[test, TARGET], predicted)), frame.index[test].to_numpy(), predicted)
