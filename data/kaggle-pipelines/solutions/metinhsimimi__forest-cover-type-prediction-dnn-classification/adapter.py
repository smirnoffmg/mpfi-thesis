"""CES adapter: Kaggle kernel metinhsimimi/forest-cover-type-prediction-dnn-classification (E70, 01.11.2026).

forest-cover-type-prediction: the tree cover of a 30 m cell. The notebook compares seven
sklearn classifiers, fits a random forest and a Keras network, and writes one submission
(cells 34–35), from the random forest. That forest is re-expressed here as a
scikit-learn Pipeline; the notebook is not executed. Cell numbers are those of
forest-cover-type-prediction-dnn-classification.ipynb.

  drop_id — Id and the target dropped from the features (cell 14; Id again in cell 34).
  scale   — StandardScaler fitted on every training row (cell 14), applied to the test
            rows with the same fit (cell 34).
  model   — RandomForestClassifier() with the library defaults (cell 20), fitted on 80 %
            of the scaled training rows, train_test_split(test_size 0.2, random_state 42)
            (cells 17, 21); the other 20 % only feed the author's printed accuracy
            (cell 22) and the network's validation.

The author sets no seed for the forest, so his own runs differ; here the run's model
seed is given to it (decision 01.11 a).

Not carried over: EDA and plots (cells 0, 5–12); the comparison of seven classifiers
on a 70/30 split (cells 16, 19), whose models the submission does not use; the
validation accuracy (cells 22–23); the Keras network (cells 25–32), trained and
evaluated but not used for the submission, and not transferable without an
sklearn-compatible step; the submission file (cell 35).

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
accuracy (the competition's), predictions are the classes.
"""

import os
from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "metinhsimimi/forest-cover-type-prediction-dnn-classification"
COMPETITION = "forest-cover-type-prediction"
TASK = "multiclass"
TARGET = "Cover_Type"
METRIC = "accuracy"
MSS_COLUMNS = ("Elevation", "Horizontal_Distance_To_Roadways", "Horizontal_Distance_To_Fire_Points")  # 20.10/4
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))


def _drop_id(X: pd.DataFrame) -> pd.DataFrame:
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
    return Pipeline([("drop_id", FunctionTransformer(_drop_id)), ("scale", StandardScaler()),
                     ("model", RandomForestClassifier(random_state=0, n_jobs=N_JOBS))])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    prepare, model = pipeline[:-1], pipeline.steps[-1][1]
    X = prepare.fit_transform(frame.loc[~test].drop(columns=[TARGET]))
    held = prepare.transform(frame.loc[test].drop(columns=[TARGET]))
    x_train, _, y_train, _ = train_test_split(X, frame.loc[~test, TARGET], test_size=0.2, random_state=42)
    model.fit(x_train, y_train)
    predicted = model.predict(held)
    return RunResult(float(accuracy_score(frame.loc[test, TARGET], predicted)), frame.index[test].to_numpy(), predicted)
