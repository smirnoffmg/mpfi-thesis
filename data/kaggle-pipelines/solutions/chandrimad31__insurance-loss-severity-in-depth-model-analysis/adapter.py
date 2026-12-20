"""CES adapter: Kaggle kernel chandrimad31/insurance-loss-severity-in-depth-model-analysis (E70, 05.11.2026).

allstate-claims-severity: the loss of an insurance claim. The notebook's submitted model
re-expressed as a scikit-learn Pipeline; the notebook is not executed. Cell numbers are
those of insurance-loss-severity-in-depth-model-analysis.ipynb.

  encode — every string column coded by a LabelEncoder fitted on the frame it is given
           (cells 35–36: train and test are coded apart, each on its own values, so a
           code names different letters in the two parts where their value sets
           differ — kept); then the 30 columns the author typed in (cells 66, 124),
           read off the importances of the forest of cells 45–47 on the full Kaggle train.
  model  — RandomForestRegressor with one tree, max_features 12, max_depth 20 (cell 114,
           "model_1n_md", named the final model in cell 123), fitted on log(loss)
           (cells 55, 66: `train_data.columns[-2]` is log_loss) of the 80 % of the training
           rows that train_test_split(test_size 0.2, random_state 12345) keeps (cell 66);
           its predictions go to the submission as they are, in log units (cells 124–126:
           the author never takes exp).

Not carried over: displays and plots (cells 2–3, 5–8, 12, 14, 22, 24, 29, 31, 33, 40, 49,
53–54, 61–64, 84–91, 99, 108–122 plots), adversarial validation (cells 17–20), correlation
tables (26–27, 37–38), the importance forest (45–47; its top 30 are typed into cell 66),
cross-validation and coefficient paths of linear models and forests (68–82, 94–98) and the
other forests (101–102, 115, 119–120): none of them reaches the submission.

Seeds: the author fixes 12345 on the split and on the forest; the split keeps 12345 and
the forest takes the run's model seed. With one tree, the forest's threads change nothing.

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric MAE
(the competition's) of the submitted values against loss; predictions are those values
(log units).
"""

import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "chandrimad31/insurance-loss-severity-in-depth-model-analysis"
COMPETITION = "allstate-claims-severity"
TASK = "regression"
TARGET = "loss"
METRIC = "mae"
MSS_COLUMNS = ("cat80", "cat79", "cat100")  # 20.10/4
# The forest is built inside the wrapper; mpfi moves these settings by name (PPS).
MODEL_PARAMS = ("max_depth", "max_features")
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))

TOP_30 = ['cat80', 'cat79', 'cat87', 'cat57', 'cat101', 'cat12', 'cont2', 'cat81', 'cat89', 'cont7',
          'cat7', 'cat10', 'cont12', 'cont11', 'cat1', 'cat72', 'cat103', 'cat94', 'cat2', 'cont3',
          'cat11', 'cat106', 'cat111', 'cat114', 'cat53', 'cat13', 'cat9', 'cont6', 'cat100', 'cat44']


class OwnLabelEncode(BaseEstimator, TransformerMixin):
    """Cells 35–36 and the column choice of cells 66/124, on whatever frame is given."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "OwnLabelEncode":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()
        for col in df.select_dtypes(include=["object", "str"]).columns:
            df[col] = LabelEncoder().fit_transform(df[col])
        return df[TOP_30]


class SplitLogForest(RegressorMixin, BaseEstimator):
    """Cells 55, 66 and 114: one-tree forest on log(loss) of the author's 80 % split."""

    def __init__(self, n_estimators: int = 1, max_features: int = 12, max_depth: int = 20,
                 split_seed: int = 12345, random_state: int = 12345) -> None:
        self.n_estimators = n_estimators
        self.max_features = max_features
        self.max_depth = max_depth
        self.split_seed = split_seed
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y: Any) -> "SplitLogForest":
        X_train, _, y_train, _ = train_test_split(
            X, np.log(np.asarray(y, dtype=float)), test_size=0.20, random_state=self.split_seed
        )
        self.forest_ = RandomForestRegressor(
            n_jobs=N_JOBS, n_estimators=self.n_estimators, max_features=self.max_features,
            max_depth=self.max_depth, random_state=self.random_state,
        ).fit(X_train, y_train)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.forest_.predict(X)


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    return Pipeline([("encode", OwnLabelEncode()), ("model", SplitLogForest())])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    train, held = frame.loc[~test], frame.loc[test]
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    pipeline.fit(train.drop(columns=[TARGET]), train[TARGET])
    predicted = pipeline.predict(held.drop(columns=[TARGET]))
    metric = float(mean_absolute_error(held[TARGET], predicted))
    return RunResult(metric, held.index.to_numpy(), predicted)
