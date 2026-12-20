"""CES adapter draft: Kaggle kernel youhanlee/3250feats-532-feats-using-shap-lb-0-436."""

from pathlib import Path

import pandas as pd

from ces_runner import kaggle

NAME = "youhanlee/3250feats-532-feats-using-shap-lb-0-436"
COMPETITION = "costa-rican-household-poverty-prediction"
TASK = "ordinal"
TARGET = "Target"
GROUP = "idhogar"
METRIC = "macro_f1"
MSS_COLUMNS = ("meaneduc", "SQBmeaned", "SQBdependency")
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
