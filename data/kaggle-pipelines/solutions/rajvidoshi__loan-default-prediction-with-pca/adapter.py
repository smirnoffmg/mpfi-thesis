"""CES adapter: Kaggle kernel rajvidoshi/loan-default-prediction-with-pca (31.10.2026).

loan-default-prediction: the loss on a loan, 0–100, scored by MAE. The author turns the
loss into default yes/no (cell 19) and submits the predicted class as the loss (cells
48–49). The notebook's model re-expressed as a scikit-learn Pipeline; the notebook is not
executed. Cell numbers are those of loan-default-prediction-with-pca.ipynb.

  columns  — the text columns of the table dropped (cell 7: the author's pandas read the
             huge integers of f137, f138, … as object), and id (cell 17 takes columns
             1–750, id is column 0).
  split    — the author's train_test_split(stratify=y, random_state=0) of the rows it is
             given (cell 20): the model is fitted on three quarters of them, the quarter
             left is the author's validation (cells 35–46) and is not used. Done in `run`
             before the pipeline, since a Pipeline step cannot drop rows; the seed 0 stays
             the author's, as split seeds do in the other adapters.
  target   — loss > 0 → 1 (cell 19).
  impute   — the column means of the fitted rows (cell 23).
  scale    — StandardScaler (cell 25).
  pca      — PCA(n_components=200) (cell 30).
  model    — LogisticRegression(solver='saga', class_weight='balanced', max_iter=500,
             random_state=1) (cell 33); the prediction is its class, as submitted.

Not carried over: EDA, correlations and plots (cells 3–5, 9–14), the full PCA fitted for
the explained-variance plot (cells 27–28), the validation report (cells 35–46), the
count plot and the submission file (cells 48–51).

On today's libraries (20.10/7): PCA's svd_solver 'auto' takes 'covariance_eigh' for 750
columns, where the author's scikit-learn took 'randomized' without a seed; the E71 check
runs the original in this same environment. saga stops at max_iter=500 before converging,
as it does for the author.

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`, regression,
not stratified), metric MAE of the submitted 0/1 against the loss, as the competition
scores it; predictions are those 0/1 classes, not labels at the class share (20.10/5):
the author's class is the submitted loss, and the balanced model gives positives at 0.5.

Data: the competition's training frame as check-data built it (E65), cached as
<data_dir>/frame.parquet on first load; its 19 columns of integers too large for int64
are kept as text.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "rajvidoshi/loan-default-prediction-with-pca"
COMPETITION = "loan-default-prediction"
TASK = "regression"
TARGET = "loss"
METRIC = "mae"
MSS_COLUMNS = ("f465", "f530", "f658")  # 20.10/4
SPLIT_SEED = kaggle.SPLIT_SEED
AUTHOR_SPLIT_SEED = 0


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    # Integers past 2**64 (f137, f138, …) are read as Python ints, which parquet cannot
    # hold; they are kept as their text, which is what they are to every model here.
    for column in frame.columns[frame.dtypes == object]:
        frame[column] = frame[column].map(lambda v: v if pd.isna(v) else str(v)).astype("str")
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def _features(frame: pd.DataFrame) -> pd.DataFrame:
    numeric = frame.select_dtypes(include="number")
    return numeric.drop(columns=["id", TARGET], errors="ignore")


def build_pipeline() -> Pipeline:
    return Pipeline([
        ("impute", SimpleImputer(strategy="mean", keep_empty_features=True)),
        ("scale", StandardScaler()),
        ("pca", PCA(n_components=200)),
        ("model", LogisticRegression(solver="saga", class_weight="balanced", max_iter=500,
                                     random_state=1)),
    ])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    train, held = frame.loc[~test], frame.loc[test]
    default = (train[TARGET] > 0).astype(int)
    fit_rows, _ = train_test_split(
        train, stratify=default, random_state=AUTHOR_SPLIT_SEED
    )
    pipeline.fit(_features(fit_rows), default.loc[fit_rows.index])
    predicted = pipeline.predict(_features(held))
    metric = mean_absolute_error(held[TARGET], predicted)
    return RunResult(float(metric), held.index.to_numpy(), np.asarray(predicted))
