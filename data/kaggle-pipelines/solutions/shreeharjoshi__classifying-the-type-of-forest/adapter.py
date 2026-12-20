"""CES adapter: Kaggle kernel shreeharjoshi/classifying-the-type-of-forest (E70, 01.11.2026).

forest-cover-type-prediction: the tree cover of a 30 m cell. The notebook's boosted
forest re-expressed as a scikit-learn Pipeline; the notebook is not executed. Cell
numbers are those of classifying-the-type-of-forest.ipynb.

  frame — Id is the index of the author's tables (cell 6), not a feature; dropped here.
  split — train_test_split(test_size 0.3, random_state 101) of the rows it is given
          (cell 11), made inside the training part; the model is fitted on its 70 %,
          the other 30 % only feeds the author's printed accuracy (cell 22).
  model — AdaBoostClassifier(estimator=RandomForestClassifier(100 trees,
          random_state 17), n_estimators 400, learning_rate 1) (cells 17, 22).
          AdaBoost gives every forest it builds a random_state drawn from its own
          generator, so the forest's 17 never reaches a fitted forest, and the author
          leaves AdaBoost unseeded: by the decision of 01.11 (a) it takes the run's
          model seed. sklearn 1.9 knows only the SAMME algorithm; the author's sklearn
          defaulted to SAMME.R (drift, 20.10/7). The first forest makes no error on
          its training rows, so AdaBoost (SAMME) stops after it, one round of 400,
          and the boosted model is that one forest.

Not carried over: the logistic regression and the first forest (cells 13–20), whose
predictions only print accuracies (the forest object is the template AdaBoost clones);
the label encoding of every column of `train` (cell 22), run after the split on a table
nothing reads again; data views (cells 5, 7, 8, 21); the submission (cells 9, 25), which
writes the predictions on the author's validation rows under test ids 15121... — the
author never predicts test.csv, so the holdout is predicted by the model of cell 22.

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
accuracy (the competition's), predictions are the classes.
"""

import os
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.ensemble import AdaBoostClassifier, RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "shreeharjoshi/classifying-the-type-of-forest"
COMPETITION = "forest-cover-type-prediction"
TASK = "multiclass"
TARGET = "Cover_Type"
METRIC = "accuracy"
MSS_COLUMNS = ("Elevation", "Horizontal_Distance_To_Roadways", "Horizontal_Distance_To_Fire_Points")  # 20.10/4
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
    forest = RandomForestClassifier(n_estimators=100, random_state=17, n_jobs=N_JOBS)
    return Pipeline([("model", AdaBoostClassifier(estimator=forest, n_estimators=400, learning_rate=1,
                                                  random_state=0))])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    seeded: dict[str, Any] = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    features = frame.drop(columns=[TARGET, "Id"])
    x_train, _, y_train, _ = train_test_split(features.loc[~test], frame.loc[~test, TARGET],
                                              test_size=0.3, random_state=101)
    pipeline.fit(x_train, y_train)
    predicted = pipeline.predict(features.loc[test])
    return RunResult(float(accuracy_score(frame.loc[test, TARGET], predicted)), frame.index[test].to_numpy(), predicted)
