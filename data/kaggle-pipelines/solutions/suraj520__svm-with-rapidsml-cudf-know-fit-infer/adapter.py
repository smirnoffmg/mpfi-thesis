"""CES adapter: Kaggle kernel suraj520/svm-with-rapidsml-cudf-know-fit-infer (E70, 03.11.2026).

forest-cover-type-prediction: the tree cover of a 30 m cell. The notebook fits RAPIDS
cuML support vector machines on a GPU and writes one submission (cells 48–51), from the
kernel that scored best on its own validation split. That model is re-expressed here as
a scikit-learn Pipeline; the notebook is not executed. Cell numbers are those of
svm-with-rapidsml-cudf-know-fit-infer.ipynb.

  features — Id and the target dropped (cell 16).
  model    — `KernelChoiceSVM`: train_test_split(test_size 0.2, random_state 42) of the
             training rows (cell 26); StandardScaler fitted on the 80 % and applied to
             both parts and to the rows to predict, cast to float32 (cells 34, 36; the
             sklearn StandardScaler and accuracy_score imported after cuML's in cell 6
             shadow them, so these two are sklearn already); LinearSVC() and SVC with
             kernels poly, rbf and sigmoid, library defaults, each fitted on the 80 % and
             scored by accuracy on the 20 % (cell 38); the first best kernel by
             np.argmax (cell 40) refitted on the same 80 % (cell 48) predicts (cell 49).
             The kernel search is a hyperparameter search over a fixed model and is part
             of fit (decision 02.11 g). The cuDF/CuPy conversions (cells 28–32, 36, 50)
             only move the same numbers to the GPU and back.

cuML's LinearSVC and SVC (GPU, not a protocol library) are replaced by scikit-learn's
classes of the same name and defaults (C 1, gamma 'scale', degree 3, coef0 0, tol 1e-3
for SVC; squared hinge, L2, C 1, tol 1e-4 for LinearSVC); the original of the E71 check
gets the same substitution (original-env/patches.md). The author's split seed (42) is
replaced by the run's model seed; the SVMs themselves are deterministic (LinearSVC
solves the primal here, n_samples > n_features).

Not carried over: the SVG diagram from an external dataset (cell 1), the package
installs (cell 4), the EDA and plots (cells 9–24, 42), the random forest fitted on all
training rows only for a feature-importance plot (cells 44–46), whose result the
submission does not use; the submission file (cells 51–52).

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
accuracy (the competition's), predictions are the classes.
"""

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.svm import SVC, LinearSVC

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "suraj520/svm-with-rapidsml-cudf-know-fit-infer"
COMPETITION = "forest-cover-type-prediction"
TASK = "multiclass"
TARGET = "Cover_Type"
METRIC = "accuracy"
MSS_COLUMNS = ("Elevation", "Horizontal_Distance_To_Roadways", "Horizontal_Distance_To_Fire_Points")  # 20.10/4
SPLIT_SEED = kaggle.SPLIT_SEED

KERNELS = ["linear", "poly", "rbf", "sigmoid"]


def drop_id(data: pd.DataFrame) -> pd.DataFrame:
    """Cell 16 (cell 32 for the test rows)."""
    return data.drop(columns=["Id"])


def make_svm(kernel: str) -> LinearSVC | SVC:
    """Cells 38 and 48."""
    if kernel == "linear":
        return LinearSVC()
    return SVC(kernel=kernel)


class KernelChoiceSVM(BaseEstimator, ClassifierMixin):
    """Cells 26, 34–40, 48–49: the kernel that wins on the author's validation split."""

    def __init__(self, random_state: int = 42) -> None:
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "KernelChoiceSVM":
        X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=self.random_state)
        self.scaler_ = StandardScaler()
        X_train_scaled = self.scaler_.fit_transform(X_train).astype(np.float32)
        X_val_scaled = self.scaler_.transform(X_val).astype(np.float32)
        accuracy_scores = []
        for kernel in KERNELS:
            svm = make_svm(kernel).fit(X_train_scaled, y_train)
            accuracy_scores.append(accuracy_score(np.asarray(y_val), np.asarray(svm.predict(X_val_scaled))))
        self.accuracy_scores_ = accuracy_scores
        self.best_kernel_ = KERNELS[int(np.argmax(accuracy_scores))]
        self.model_ = make_svm(self.best_kernel_).fit(X_train_scaled, y_train)
        self.classes_ = self.model_.classes_
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return np.asarray(self.model_.predict(self.scaler_.transform(X).astype(np.float32)))


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    return Pipeline([("features", FunctionTransformer(drop_id)), ("model", KernelChoiceSVM())])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    seeded: dict[str, Any] = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    features = frame.drop(columns=[TARGET])
    pipeline.fit(features.loc[~test], frame.loc[~test, TARGET])
    predicted = pipeline.predict(features.loc[test])
    return RunResult(float(accuracy_score(frame.loc[test, TARGET], predicted)), frame.index[test].to_numpy(), predicted)
