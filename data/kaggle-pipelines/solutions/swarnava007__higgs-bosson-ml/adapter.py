"""CES adapter: Kaggle kernel swarnava007/higgs-bosson-ml (E70).

higgs-boson: whether an event is a Higgs boson decay (signal, Label "s") or background.
The notebook compares models for Label and for Weight and writes one file
(Final_csv.csv) whose Predicted_Label comes from the grid-searched random forest, which
the author names the best model (cells 87, 116, 122). That forest is re-expressed as an
imblearn Pipeline; the notebook is not executed. Cell numbers are those of
higgs-bosson-ml.ipynb.

  columns — EventId dropped (cell 15; Weight, which the author drops there too, is not
            in the frame: a train-only column, 12.10/12), then the seven columns with
            most -999.0 values (cells 26, 31, 119). Cell 27 turns their -999.0 into NaN
            just before they are dropped, so it changes nothing.
  scale   — StandardScaler fitted on the very table it scales (cells 39, 121): the
            training part when fitting, the holdout on its own when predicting, as the
            author refits a new scaler on the test file.
  smote   — SMOTE(random_state 42) over the whole scaled training table (cell 43); then
            train_test_split(train_size 0.8, random_state 42) of the oversampled rows
            (cell 47), done in `run`; the other 20 % only feed his printed scores.
  model   — GridSearchCV of RandomForestClassifier(random_state 42) over max_depth
            5/11/13/15, min_samples_leaf 5/10/20/30, n_estimators 25/30/50, 4-fold CV,
            scoring F1, refitted on the 80 % (cells 72–73); its best forest predicts.

The run's model seed goes to the forest and to SMOTE (at seed 42 both are the author's);
the author's split keeps its seed 42. The 4-fold CV of a classifier is unshuffled, so
the search draws nothing.

Not carried over: EDA and plots (cells 4, 9–14, 18–30, 40, 44, 78), the other Label
models — logistic regression, decision trees and their grid search, AdaBoost — and
their scores (cells 50–71, 74–75, 81–87), which no output uses; the whole Weight part
(cells 88–117, 125): Weight is a train-only column and not the competition's target;
the output file and the AMS of single labels (cells 123–135).

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
ROC AUC (the competition's AMS needs Weight; the author prints ROC AUC on his own
validation), predictions are labels at the training part's class share (20.10/5).

Data: the competition's training frame as check-data built it (E65), Label coded 1/0,
cached as <data_dir>/frame.parquet on first load.
"""

import os
from pathlib import Path
from typing import Any

import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.preprocessing import StandardScaler

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "swarnava007/higgs-bosson-ml"
COMPETITION = "higgs-boson"
TASK = "binary"
TARGET = "Label"
METRIC = "roc_auc"
MSS_COLUMNS = ("DER_mass_MMC", "DER_mass_transverse_met_lep", "DER_mass_vis")  # 20.10/4
SPLIT_SEED = kaggle.SPLIT_SEED
AUTHOR_SPLIT_SEED = 42

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))
DROP_COLUMNS_AUTHOR = ["DER_deltaeta_jet_jet", "DER_mass_jet_jet", "DER_prodeta_jet_jet",
                       "DER_lep_eta_centrality", "PRI_jet_subleading_pt", "PRI_jet_subleading_eta",
                       "PRI_jet_subleading_phi"]
PARAM_GRID = {
    "max_depth": [5, 11, 13, 15],
    "min_samples_leaf": [5, 10, 20, 30],
    "n_estimators": [25, 30, 50],
}


class OwnScale(BaseEstimator, TransformerMixin):
    """Cells 39, 121: a new StandardScaler fitted on the table being scaled."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "OwnScale":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = X.copy()
        out[out.columns] = StandardScaler().fit_transform(out[out.columns])
        return out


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
    columns = ColumnTransformer([("drop", "drop", ["EventId", *DROP_COLUMNS_AUTHOR])],
                                remainder="passthrough", verbose_feature_names_out=False)
    search = GridSearchCV(RandomForestClassifier(random_state=AUTHOR_SPLIT_SEED, n_jobs=N_JOBS),
                          param_grid=PARAM_GRID, cv=4, n_jobs=N_JOBS, scoring="f1")
    return Pipeline([
        ("columns", columns.set_output(transform="pandas")),
        ("scale", OwnScale()),
        ("smote", SMOTE(random_state=AUTHOR_SPLIT_SEED)),
        ("model", search),
    ])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    steps = [step for _, step in pipeline.steps[:-1]]
    model = pipeline.steps[-1][1]
    before = [s for s in steps if not hasattr(s, "fit_resample")]
    samplers = [s for s in steps if hasattr(s, "fit_resample")]

    def through(X: pd.DataFrame, fit: bool = False) -> pd.DataFrame:
        for step in before:
            X = step.fit_transform(X) if fit else step.transform(X)
        return X

    train = frame.loc[~test]
    X, y = through(train.drop(columns=[TARGET]), fit=True), train[TARGET]
    # The author oversamples the whole scaled table, then splits 80/20 (cells 43, 47).
    for sampler in samplers:
        X, y = sampler.fit_resample(X, y)
    x_train, _, y_train, _ = train_test_split(X, y, train_size=0.8, random_state=AUTHOR_SPLIT_SEED)
    model.fit(x_train, y_train)
    held = through(frame.loc[test].drop(columns=[TARGET]))
    probabilities = model.predict_proba(held)[:, 1]
    metric = roc_auc_score(frame.loc[test, TARGET], probabilities)
    labels = kaggle.labels_at_share(probabilities, float(frame.loc[~test, TARGET].mean()))
    return RunResult(float(metric), frame.index[test].to_numpy(), labels)
