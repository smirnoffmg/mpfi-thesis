"""CES adapter: Kaggle kernel saumyaraj1/forest-cover-type-eda-extra-trees (E70, 02.11.2026).

forest-cover-type-prediction: the tree cover of a 30 m cell. The notebook's last
submission (my_submission3, cell 91; 21.10/1) re-expressed as a scikit-learn Pipeline;
the notebook is not executed. Cell numbers are those of the .ipynb.

  features — columns with zero standard deviation in the training rows dropped (cell 7)
             from both parts; the author drops Soil_Type7 and Soil_Type15 from test by
             name (cell 8), the columns cell 7 printed on the full Kaggle train. On our
             training part Soil_Type25 is constant too, so the hardcoded test drop leaves
             one column more than the model was fitted on and the prediction fails; the
             test drops exactly the columns cell 7 dropped, here and in the original
             (02.11 (e), patches-modern.md). Id dropped (cells 20, 54). New columns in
             the author's order: net_hyd_distance (cell 17), mean_distance_aminity
             (cell 18), closeness1–3 (cell 19), Elevation_roadways, Elevation_vd,
             Elevation_hd (cell 31).
  model    — the author's two-stage classifier (cells 53–89):
             gate   ExtraTreesClassifier(n_estimators 1000, random_state 123) on classes
                    1–2 against 3–7 (cells 55–59), predicts the group of a test row
                    (cells 60–61);
             1–2    AdaBoostClassifier(estimator ExtraTreesClassifier(1000), n_estimators
                    10) fitted on the training rows of classes 1 and 2 (cells 57, 63–66),
                    predicts the rows the gate sent to 0 (cells 68–70);
             3–7    the same AdaBoost refitted on the rows of classes 3–7 (cells 72–79;
                    cell 76 rebinds `ex` to a 500-tree forest, but `ex1` still holds the
                    1000-tree one of cell 57), predicts the rows the gate sent to 1
                    (cells 81–84); both parts joined in row order (cells 85–89).
             The author seeds the forests (123) but not the AdaBoost, which reseeds its
             forests from its own generator; here the run's model seed goes to the gate
             and to both AdaBoost (02.11 (a)).

Not carried over: listing ../input (cell 0), the Keras imports (cell 1, never used), EDA
and plots (cells 4–6, 10–16, 24–30, 43–45, 48, 67, 78), the random forest for feature
importances (cells 21–25), the cross-validation scores and confusion matrices (cells 34–36,
38, 46–52, 58, 65, 77), the first submission of a single ExtraTrees (cells 37–42, not
written to a file; replaced by the last one, 21.10/1). Cell 80 drops a column `real` that
`test` never had (it was added to the copy `data_test`, cell 70) and raises KeyError on
any data; it changes nothing and is skipped in the original (patches-modern.md).

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
accuracy (the competition's), predictions are the classes.
"""

import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.ensemble import AdaBoostClassifier, ExtraTreesClassifier
from sklearn.metrics import accuracy_score
from sklearn.pipeline import Pipeline

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "saumyaraj1/forest-cover-type-eda-extra-trees"
COMPETITION = "forest-cover-type-prediction"
TASK = "multiclass"
TARGET = "Cover_Type"
METRIC = "accuracy"
MSS_COLUMNS = ("Elevation", "Horizontal_Distance_To_Roadways", "Horizontal_Distance_To_Fire_Points")  # 20.10/4
# The forests are built inside fit, out of mpfi's reach; these settings reach all three.
MODEL_PARAMS = ("n_estimators", "min_samples_leaf")
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))


class AuthorFeatures(BaseEstimator, TransformerMixin):
    """Cells 7–8, 17–19, 31 and the Id drop of cell 54."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorFeatures":
        self.constant_ = [c for c in X.columns if X[c].std() == 0]
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.drop(columns=self.constant_).copy()
        df["net_hyd_distance"] = np.sqrt(df["Vertical_Distance_To_Hydrology"] ** 2 + df["Horizontal_Distance_To_Hydrology"] ** 2)
        df["mean_distance_aminity"] = (df["Horizontal_Distance_To_Hydrology"] + df["Horizontal_Distance_To_Roadways"] + df["Horizontal_Distance_To_Fire_Points"]) / 3
        df["closeness1"] = df["Horizontal_Distance_To_Hydrology"] - df["Horizontal_Distance_To_Roadways"]
        df["closeness2"] = df["Horizontal_Distance_To_Hydrology"] - df["Horizontal_Distance_To_Fire_Points"]
        df["closeness3"] = df["Horizontal_Distance_To_Roadways"] - df["Horizontal_Distance_To_Fire_Points"]
        df["Elevation_roadways"] = df["Elevation"] - .02 * df["Horizontal_Distance_To_Roadways"]
        df["Elevation_vd"] = df["Elevation"] - df["Vertical_Distance_To_Hydrology"]
        df["Elevation_hd"] = df["Elevation"] - .2 * df["Horizontal_Distance_To_Hydrology"]
        return df.drop(columns=["Id"])


class TwoStageExtraTrees(ClassifierMixin, BaseEstimator):
    """Cells 53–89: a gate between classes 1–2 and 3–7, then a boosted forest within each group."""

    def __init__(self, n_estimators: int = 1000, n_boost: int = 10, min_samples_leaf: int = 1,
                 random_state: int = 123) -> None:
        self.n_estimators = n_estimators
        self.n_boost = n_boost
        self.min_samples_leaf = min_samples_leaf
        self.random_state = random_state

    def _forest(self) -> ExtraTreesClassifier:
        return ExtraTreesClassifier(random_state=self.random_state, n_estimators=self.n_estimators,
                                    min_samples_leaf=self.min_samples_leaf, n_jobs=N_JOBS)

    def _boosted(self) -> AdaBoostClassifier:
        return AdaBoostClassifier(estimator=self._forest(), n_estimators=self.n_boost,
                                  random_state=self.random_state)

    def fit(self, X: pd.DataFrame, y: Any) -> "TwoStageExtraTrees":
        y = pd.Series(np.asarray(y), index=X.index)
        self.classes_ = np.unique(y)
        first = y.isin([1, 2])
        self.gate_ = self._forest().fit(X, (~first).astype(int))
        self.first_ = self._boosted().fit(X[first], y[first])
        self.rest_ = self._boosted().fit(X[~first], y[~first])
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        group = self.gate_.predict(X)
        predicted = np.zeros(len(X), dtype=self.classes_.dtype)
        for value, model in ((0, self.first_), (1, self.rest_)):
            rows = group == value
            if rows.any():
                predicted[rows] = model.predict(X[rows])
        return predicted


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    return Pipeline([("features", AuthorFeatures()), ("model", TwoStageExtraTrees())])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    features = frame.drop(columns=[TARGET])
    pipeline.fit(features.loc[~test], frame.loc[~test, TARGET])
    predicted = pipeline.predict(features.loc[test])
    metric = accuracy_score(frame.loc[test, TARGET], predicted)
    return RunResult(float(metric), frame.index[test].to_numpy(), predicted)
