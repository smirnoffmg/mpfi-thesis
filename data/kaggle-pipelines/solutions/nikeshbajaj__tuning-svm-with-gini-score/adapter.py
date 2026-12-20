"""CES adapter: Kaggle kernel nikeshbajaj/tuning-svm-with-gini-score (E70, 03.11.2026).

liberty-mutual-group-property-inspection-prediction: the hazard score of a property,
scored by normalized Gini. The script's model re-expressed as a scikit-learn Pipeline;
the script is not executed. Line numbers are those of tuning-svm-with-gini-score.py.

  features — Hazard taken off (lines 43–44); the Id column stays a feature, as the
             author reads the CSV without an index (lines 40–41); every column whose
             value in the second training row is a string label encoded over training
             and test rows together (lines 52–57), here fitted on every row at once,
             the training part first and the holdout after; a float matrix
             (lines 59–60).
  scale    — each column centred and divided by its mean and population standard
             deviation over the training rows, applied to the test rows (lines 65–68).
  model    — svm.SVR(C=10, kernel rbf, gamma 1/n_features, max_iter=100, shrinking,
             tol 0.001, epsilon 0.1) fitted on all training rows (lines 72–73, 86),
             predicting the test rows (line 88).

Not carried over: the 80/20 train_test_split, the fit on its 80 % and the two printed
Gini scores (lines 70, 79–83) — a validation printout whose model the script refits on
all training rows before predicting; the Gini function (lines 15–35) feeds only those
prints; the submission file (lines 90–92); `columns` and `test_ind` (lines 46–47) feed
only that file.

Today's libraries (20.10/7): sklearn.cross_validation is sklearn.model_selection (used
only by the validation printout); gamma=0.0 meant 1/n_features in the scikit-learn of
2015 (svm/base.py of 0.16: "if (self.kernel in ['poly', 'rbf']) and (self.gamma == 0):
self._gamma = 1.0 / X.shape[1]"), which is gamma='auto' today; scikit-learn 1.9.1 takes
gamma=0.0 literally (a kernel of ones). degree and coef0 do nothing for rbf.

The model has no random step: libsvm draws random numbers only for probability
estimates, so the model seed changes nothing and the noise between seeds is zero.

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
normalized Gini (the competition's), predictions are the SVR scores.

Data: the competition's training frame as check-data built it (E65), cached as
<data_dir>/frame.parquet on first load.
"""

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn import svm
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "nikeshbajaj/tuning-svm-with-gini-score"
COMPETITION = "liberty-mutual-group-property-inspection-prediction"
TASK = "regression"
TARGET = "Hazard"
METRIC = "normalized_gini"
MSS_COLUMNS = ("T1_V2", "T1_V1", "T1_V11")  # 20.10/4
SPLIT_SEED = kaggle.SPLIT_SEED


class LabelEncodeStrings(BaseEstimator, TransformerMixin):
    """Lines 49–60 over every row given: string columns label encoded, as floats."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "LabelEncodeStrings":
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        rows = np.array(X)
        for i in range(rows.shape[1]):
            if type(rows[1, i]) is str:
                rows[:, i] = LabelEncoder().fit_transform(list(rows[:, i]))
        return rows.astype(float)


class AuthorStandardize(BaseEstimator, TransformerMixin):
    """Lines 65–68: (x − mean) / std with the training rows' mean and population std."""

    def fit(self, X: np.ndarray, y: Any = None) -> "AuthorStandardize":
        self.mean_ = np.mean(X, axis=0)
        self.std_ = np.std(X, axis=0)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        return (X - self.mean_) / (self.std_)


def normalized_gini(y: np.ndarray, p: np.ndarray) -> float:
    def gini(a: np.ndarray, b: np.ndarray) -> float:
        rows = np.asarray(np.c_[a, b, np.arange(len(a))], dtype=float)
        rows = rows[np.lexsort((rows[:, 2], -rows[:, 1]))]
        return float((rows[:, 0].cumsum().sum() / rows[:, 0].sum() - (len(a) + 1) / 2) / len(a))

    return gini(y, p) / gini(y, y)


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
        ("features", LabelEncodeStrings()),
        ("scale", AuthorStandardize()),
        ("model", svm.SVR(C=10.0, kernel="rbf", degree=3, gamma="auto", max_iter=100,
                          shrinking=True, tol=0.001, verbose=False, coef0=0.0, epsilon=0.1)),
    ])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    train, held = frame.loc[~test], frame.loc[test]
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    prepare, rest = pipeline[:1], pipeline[1:]
    rows = prepare.fit_transform(pd.concat([train, held]).drop(columns=[TARGET]))
    n = len(train)
    rest.fit(rows[:n], train[TARGET].to_numpy())
    predicted = rest.predict(rows[n:])
    metric = normalized_gini(held[TARGET].to_numpy(), predicted)
    return RunResult(metric, held.index.to_numpy(), predicted)
