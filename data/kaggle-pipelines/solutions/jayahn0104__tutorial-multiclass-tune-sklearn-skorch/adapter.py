"""STUB, not an adapter: jayahn0104/tutorial-multiclass-tune-sklearn-skorch (E70, failed 05.11.2026).

Only load_frame and the competition constants, so that tools/parts.py can write the shared
training part and holdout; build_pipeline and run are not written (see check.json, e70.reason:
the 2-hour rule; the original runs in the env with the shims of original-env/patches.md).
The model to carry over is the submission of cell 67: stacking of RandomForestClassifier,
XGBClassifier and a skorch MLP (hyperparameters from the TuneSearchCV/hyperopt searches of cells
45, 47, 49, run inside fit, 02.11 g), out-of-fold probabilities from KFold(5, shuffle, 2022) fed to
LogisticRegression(l2, max_iter 1000), preprocessing of cells 12-35 (Euclidean distance, Aspect
bins, get_dummies and MinMaxScaler over train and test together, IsolationForest outlier filter).
"""

from pathlib import Path

import pandas as pd

from ces_runner import kaggle

NAME = "jayahn0104/tutorial-multiclass-tune-sklearn-skorch"
COMPETITION = "forest-cover-type-prediction"
TASK = "multiclass"
TARGET = "Cover_Type"
METRIC = "accuracy"
MSS_COLUMNS = ("Elevation", "Horizontal_Distance_To_Roadways", "Horizontal_Distance_To_Fire_Points")  # 20.10/4
SPLIT_SEED = kaggle.SPLIT_SEED


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline():
    raise NotImplementedError


def run(pipeline, frame, model_seed, split_seed):
    raise NotImplementedError
