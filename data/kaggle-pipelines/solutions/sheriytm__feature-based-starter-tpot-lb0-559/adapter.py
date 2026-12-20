"""CES adapter: Kaggle kernel sheriytm/feature-based-starter-tpot-lb0-559 (E70, 01.11.2026).

mercedes-benz-greener-manufacturing: the time a car spends on the test bench. The
notebook's pipeline re-expressed as a scikit-learn Pipeline; the notebook is not
executed. Cell numbers are those of feature-based-starter-tpot-lb0-559.ipynb.

  encode — every text column label encoded over the training and test rows together
           (cell 6); like the author's concatenation it is fitted on every row at once,
           training part first. The columns the model sees are all of the table but the
           target, ID included (cell 9, `usable_columns`), as a matrix (`.values`).
  model  — the training rows split 75/25 (cell 12), and TPOTRegressor(generations 2,
           population 6) fitted on the 75 % (cell 13): TPOT's genetic search over its
           default regression configuration, scored by 5-fold CV MSE, ending in the best
           pipeline refitted on those rows, which predicts the holdout (cell 15). The
           25 % serve only the printed validation score (cell 14) and are never fitted.

Not transferred: the five decompositions (tSVD, PCA, FastICA, Gaussian and sparse random
projections, 20 components each; cell 7) and their columns (cell 8) — `usable_columns`
is taken in cell 8 before the columns are appended, so none of them reaches the model;
the printed score (cell 14), the submission file (cell 15) and the pipeline export
(cell 16); data views and plots (cells 4–5).

The author seeds neither the split nor TPOT (01.11/a): here both take the run's model
seed. His column order is that of a Python set of names (`list(set(...))`), which
changes with the process's hash seed; here it is the table's own order, as in the E71
run of the original (patches.md). TPOT's update check (network) is switched off and it
prints nothing; neither touches the search.

Environment: TPOT 0.12.2, the last release with the author's API (TPOT 1.x is another
algorithm); it hands estimator classes to is_classifier, which scikit-learn 1.6+ refuses,
so this adapter pins scikit-learn 1.5.2. Each run repeats TPOT's search, so a disturbed
run may end in a different pipeline; at seeds 0 and 1 the search ended in
AdaBoostRegressor (learning rate 0.001, 100 trees; loss linear at 0, square at 1).

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric R²
(the competition's), predictions are times.
"""

import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder
from tpot import TPOTRegressor

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "sheriytm/feature-based-starter-tpot-lb0-559"
COMPETITION = "mercedes-benz-greener-manufacturing"
TASK = "regression"
TARGET = "y"
METRIC = "r2"
MSS_COLUMNS = ("X0", "X127", "X314")  # 20.10/4
# The pipeline TPOT ends with is built in fit, out of reach; the search itself is moved.
MODEL_PARAMS = ("generations", "population_size")
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))


class AuthorLabelEncoding(BaseEstimator, TransformerMixin):
    """Cell 6 over every row it is given."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorLabelEncoding":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = X.copy()
        for c in out.columns:
            if out[c].dtype == object or pd.api.types.is_string_dtype(out[c]):
                lbl = LabelEncoder()
                lbl.fit(list(out[c].values))
                out[c] = lbl.transform(list(out[c].values))
        return out


class SplitTPOT(RegressorMixin, BaseEstimator):
    """Cells 12–13: TPOT's search on three quarters of the rows it is given."""

    def __init__(self, train_size: float = 0.75, generations: int = 2,
                 population_size: int = 6, random_state: int = 0) -> None:
        self.train_size = train_size
        self.generations = generations
        self.population_size = population_size
        self.random_state = random_state

    def fit(self, X: Any, y: Any) -> "SplitTPOT":
        X_train, _, y_train, _ = train_test_split(
            np.asarray(X), np.asarray(y), train_size=self.train_size,
            test_size=1 - self.train_size, random_state=self.random_state)
        self.tpot_ = TPOTRegressor(generations=self.generations, population_size=self.population_size,
                                   verbosity=0, random_state=self.random_state, n_jobs=N_JOBS,
                                   disable_update_check=True)
        self.tpot_.fit(X_train, y_train)
        return self

    def predict(self, X: Any) -> np.ndarray:
        return np.asarray(self.tpot_.predict(np.asarray(X)))


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    return Pipeline([("encode", AuthorLabelEncoding()), ("model", SplitTPOT())])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    train, held = frame.loc[~test], frame.loc[test]
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    prepare, model = pipeline[:-1], pipeline.steps[-1][1]
    features = prepare.fit_transform(pd.concat([train, held]).drop(columns=[TARGET]))
    model.fit(features.iloc[:len(train)], train[TARGET].to_numpy())
    predicted = model.predict(features.iloc[len(train):])
    return RunResult(float(r2_score(held[TARGET], predicted)), held.index.to_numpy(), predicted)
