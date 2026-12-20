"""CES adapter: Kaggle kernel foxeyjoker/springleaf-marketing-response (E70, 05.11.2026).

springleaf-marketing-response: whether a customer responds to a mailing. The notebook
(markdown cell 0: "almost as is" from harshsinha/rnadom-forest) fits a linear SVC on a
few hundred rows. Cell numbers are those of the .ipynb; the notebook is not executed.

  columns  — the first 100 of the columns VAR_0001–VAR_1934 left after the author's
             hand-typed drop lists (mixCol, alphaCol, placeCol, dtCol, cell 3; the cut
             to 100, cell 4), VAR_0001–VAR_0137; VAR_0002 and VAR_0003 read as uint16 as
             the author's `types` dict says (cell 2); only numeric columns kept
             (`_get_numeric_data`, cells 6 and 10: VAR_0001 and VAR_0005 are text), gaps
             filled with 0.
  rows     — the first 500 training rows without the 107th line of the file
             (`skiprows=[107], nrows=500`, cell 6), i.e. without row 106 counted from 0.
  model    — VarianceThreshold(0.8·0.2) fitted on those 500 rows, `preprocessing.scale`
             and an l2 Normalizer (cell 6); a 0.33 split with random_state 42 (cell 6),
             and SVC(C=1, linear, degree 10, gamma 1, tol 1e-3, cache 1000) fitted on its
             335 training rows (cell 8). The prediction rows go through the fitted
             selector, then are scaled with their own mean and deviation and normalised
             (cell 10), and the SVC predicts (cell 11).

The author submits SVC labels to a ROC AUC competition; the adapter returns the score
those labels are taken from, the SVC decision function (no probabilities: probability=
False). The SVC's random_state is ignored when probability is False, and the split seed
42 is the author's, kept fixed: the model seed changes nothing in this pipeline. Not
carried over: the full read of train.csv in cell 3 (feeds nothing), the read of 500 test
rows in cell 6 (overwritten in cell 10), the validation scores of cell 8 (printed only),
the submission file.

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
ROC AUC of the decision function, predictions are labels at the training part's class
share (20.10/5).

Data: the competition's training frame as check-data built it (E65), cached as
<data_dir>/frame.parquet on first load.
"""

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn import preprocessing, svm
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.feature_selection import VarianceThreshold
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "foxeyjoker/springleaf-marketing-response"
COMPETITION = "springleaf-marketing-response"
TASK = "binary"
TARGET = "target"
METRIC = "roc_auc"
MSS_COLUMNS = ("VAR_1082", "VAR_1180", "VAR_1081")  # 20.10/4
SPLIT_SEED = kaggle.SPLIT_SEED

MIX_COL = [8, 9, 10, 11, 12, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 38, 39,
           40, 41, 42, 43, 44, 45, 73, 74, 98, 99, 100, 106, 107, 108, 156, 157, 158, 159, 166,
           167, 168, 169, 176, 177, 178, 179, 180, 181, 182, 183, 184, 185, 186, 187, 188, 189,
           190, 191, 192, 193, 194, 195, 196, 197, 202, 205, 206, 207, 208, 209, 210, 211, 212,
           213, 214, 215, 216, 218, 219, 220, 221, 222, 223, 224, 225, 240, 371, 372, 373, 374,
           375, 376, 377, 378, 379, 380, 381, 382, 383, 384, 385, 386, 387, 388, 389, 390, 391,
           392, 393, 394, 395, 396, 397, 398, 399, 400, 401, 402, 403, 404, 405, 406, 427, 428,
           429, 430, 431, 432, 433, 434, 435, 436, 437, 438, 439, 440, 441, 442, 443, 444, 445,
           446, 447, 448, 449, 450, 451, 452, 453, 454, 455, 456, 457, 458, 459, 460, 461, 462,
           463, 464, 465, 466, 467, 468, 469, 470, 471, 472, 473, 474, 475, 476, 477, 478, 479,
           480, 481, 492, 493, 494, 495, 496, 497, 498, 499, 500, 501, 502, 503, 504, 505, 506,
           507, 508, 509, 510, 511, 512, 513, 518, 519, 520, 521, 522, 523, 524, 525, 526, 527,
           528, 529, 530, 840]
ALPHA_COL = [283, 305, 325, 352, 353, 354, 1934]
PLACE_COL = [200, 274, 342]
DT_COL = [75, 204, 217]
RM_COL = MIX_COL + ALPHA_COL + PLACE_COL + DT_COL
COLUMNS = ["VAR_" + str(i).zfill(4) for i in range(1, 1935) if i not in RM_COL][:100]
# The entries of the author's `types` dict (cell 2) among COLUMNS.
TYPES = {"VAR_0002": np.uint16, "VAR_0003": np.uint16}
N_ROWS = 500
SKIPPED_ROW = 106


class AuthorColumns(BaseEstimator, TransformerMixin):
    """Cells 3–4, 6 and 10: the 100 columns, their numeric part, gaps as 0."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorColumns":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        chosen = X[COLUMNS].astype(TYPES)
        return chosen._get_numeric_data().fillna(0)


class AuthorSVC(ClassifierMixin, BaseEstimator):
    """Cells 6, 8, 10–11: 500 head rows, variance filter, scaling, a split and a linear SVC."""

    def __init__(self, n_rows: int = N_ROWS, skipped_row: int = SKIPPED_ROW,
                 split_seed: int = 42, random_state: int | None = None) -> None:
        self.n_rows = n_rows
        self.skipped_row = skipped_row
        self.split_seed = split_seed
        self.random_state = random_state

    def _scaled(self, X: pd.DataFrame) -> np.ndarray:
        scaled = preprocessing.scale(self.select_.transform(X))
        return preprocessing.Normalizer().fit(scaled).transform(scaled)

    def fit(self, X: pd.DataFrame, y: Any) -> "AuthorSVC":
        positions = [i for i in range(len(X)) if i != self.skipped_row][: self.n_rows]
        rows, target = X.iloc[positions], np.asarray(y).ravel()[positions]
        self.select_ = VarianceThreshold(threshold=(.8 * (1 - .8))).fit(rows)
        X_train, _, y_train, _ = train_test_split(
            self._scaled(rows), target, test_size=0.33, random_state=self.split_seed
        )
        self.svc_ = svm.SVC(C=1.0, kernel='linear', degree=10, gamma=1.00, coef0=0.0,
                            shrinking=True, probability=False, tol=0.001, cache_size=1000,
                            class_weight=None, verbose=False, max_iter=-1,
                            random_state=self.random_state)
        self.svc_.fit(X_train, np.array(y_train))
        self.classes_ = self.svc_.classes_
        return self

    def decision_function(self, X: pd.DataFrame) -> np.ndarray:
        return self.svc_.decision_function(self._scaled(X))

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.svc_.predict(self._scaled(X))


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    return Pipeline([("columns", AuthorColumns()), ("model", AuthorSVC())])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    features = frame.drop(columns=[TARGET])
    pipeline.fit(features.loc[~test], frame.loc[~test, TARGET])
    scores = pipeline.decision_function(features.loc[test])
    metric = roc_auc_score(frame.loc[test, TARGET], scores)
    labels = kaggle.labels_at_share(scores, float(frame.loc[~test, TARGET].mean()))
    return RunResult(float(metric), frame.index[test].to_numpy(), labels)
