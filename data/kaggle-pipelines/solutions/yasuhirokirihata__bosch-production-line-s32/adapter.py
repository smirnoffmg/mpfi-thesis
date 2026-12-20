"""CES adapter: Kaggle kernel yasuhirokirihata/bosch-production-line-s32 (E70, 01.11.2026).

bosch-production-line-performance: whether a part fails quality control. The notebook's
LightGBM model on the five columns of station 32 re-expressed as a scikit-learn Pipeline;
the notebook is not executed. Cell numbers are those of bosch-production-line-s32.ipynb.

  load     — the shared frame holds train_numeric only; the author also reads three
             columns of train_categorical (L3_S32_F3851, F3853, F3854, as strings) and one
             of train_date (L3_S32_D3852) for the same parts (cells 4, 7). They are the
             parts' own values, not fitted to anything, so they are read once for the
             frame's Ids and kept as frame columns. The author's nrows=300000 covers every
             row of our training part.
  encode   — the categorical columns with gaps as the string 'NaN' through a LabelEncoder
             fitted on the author's fixed list of 108 values, as int8 (cells 3, 9); the
             model sees the three codes, L3_S32_F3850 and L3_S32_D3852 in that order
             (cell 10, cell 13: Id and Response dropped).
  model    — lgb.train, binary, 100 iterations (num_iterations in the parameters overrides
             num_boost_round 200), lr 0.1, 31 leaves, depth 5, min_data_in_leaf 20, seed
             134, no built-in metric; early stopping after 100 rounds on the author's MCC
             at 0.5 (cell 5) of a random quarter of the rows it is trained on
             (train_test_split, random_state 42, cell 13); prediction at the best
             iteration (cells 14, 17).

Not carried over: the AUC/precision/recall print on the author's quarter (cell 14), the
feature importances (cell 16), the 0.03 threshold of the submission (cell 17), since the
decision is taken at the class share (20.10/5), timing prints and the MCC plot (cells
18–22), the encoding of the whole test_categorical (cell 24, a file for later use).
The author's evals_result keyword is gone from LightGBM 4; recording the evaluation does
not change the model.

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
ROC AUC, predictions are labels at the training part's class share (20.10/5).
"""

import os
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.metrics import matthews_corrcoef, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder

from ces_runner import kaggle
from ces_runner.adapter import RunResult
from kaggle_frame import cli as frame_cli

NAME = "yasuhirokirihata/bosch-production-line-s32"
COMPETITION = "bosch-production-line-performance"
TASK = "binary"
TARGET = "Response"
METRIC = "roc_auc"
MSS_COLUMNS = ("L1_S24_F1316", "L1_S25_F2877", "L1_S24_F1255")  # 20.10/4
# The LightGBM settings live inside the wrapper; mpfi moves them by name (PPS).
MODEL_PARAMS = ("max_depth", "min_data_in_leaf")
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))
CHUNKSIZE = 100000
CAT_COLS = ['L3_S32_F3851', 'L3_S32_F3853', 'L3_S32_F3854']
NUM_COLS = ['L3_S32_F3850']
DATE_COLS = ['L3_S32_D3852']
ALL_CATS = ['NaN', 'T-18748192', 'T-2147481664', 'T-21474819', 'T-2147482176', 'T-2147482432',
            'T-21474825', 'T-2147482688', 'T-2147482816', 'T-2147482944', 'T-2147483646',
            'T-2147483647', 'T-2147483648', 'T-21474872', 'T1', 'T11141888', 'T1132',
            'T113776', 'T1152', 'T12', 'T12582912', 'T128', 'T1310', 'T132', 'T134217728',
            'T1372', 'T143', 'T145', 'T16', 'T16384', 'T16512', 'T16777216', 'T16777232',
            'T16777248', 'T16777472', 'T16777557', 'T16779428', 'T16793941', 'T178258',
            'T18436', 'T2', 'T24', 'T2516', 'T25165824', 'T256', 'T262144', 'T262656',
            'T268', 'T26808', 'T268435456', 'T3', 'T32', 'T32896', 'T331648', 'T33554432',
            'T33554448', 'T33554944', 'T36992', 'T393216', 'T3942', 'T4', 'T41944',
            'T4325376', 'T43968', 'T4718592', 'T48', 'T48576', 'T488', 'T492', 'T5', 'T512',
            'T514', 'T518', 'T52', 'T524288', 'T524544', 'T544', 'T55424', 'T56',
            'T589824', 'T6', 'T618624', 'T63616', 'T64', 'T6553', 'T65536', 'T678864',
            'T7', 'T748928', 'T7808', 'T786432', 'T786944', 'T8', 'T83888', 'T8389632',
            'T8651776', 'T86752', 'T8768', 'T8912896', 'T9', 'T917', 'T9174', 'T9175552',
            'T91764', 'T96', 'T96112', 'T97', 'T98']
LGB_PARAMS = {"objective": "binary", "metric": "None", "num_iterations": 100, "learning_rate": 0.1,
              "num_leaves": 31, "early_stopping_round": 100, "verbosity": -1}


class Station32Codes(BaseEstimator, TransformerMixin):
    """Cells 3, 9, 10: label codes of the fixed category list, then the numeric and date columns."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "Station32Codes":
        self.encoder_ = LabelEncoder().fit(ALL_CATS)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        cats = X[CAT_COLS].astype(object).fillna('NaN')
        codes = pd.DataFrame({c: self.encoder_.transform(cats[c].to_numpy()) for c in CAT_COLS}).astype('int8')
        rest = X[NUM_COLS + DATE_COLS].reset_index(drop=True)
        return pd.concat([codes, rest], axis=1)


def _mcc(y_hat: np.ndarray, data: lgb.Dataset) -> tuple[str, float, bool]:
    return 'mcc', matthews_corrcoef(data.get_label(), np.round(y_hat)), True


class MccStoppedLightGBM(ClassifierMixin, BaseEstimator):
    """Cell 13: lgb.train stopping on MCC of a random quarter of the rows it is given."""

    def __init__(self, random_state: int = 134, valid_seed: int = 42, max_depth: int = 5,
                 min_data_in_leaf: int = 20) -> None:
        self.random_state = random_state
        self.valid_seed = valid_seed
        self.max_depth = max_depth
        self.min_data_in_leaf = min_data_in_leaf

    def fit(self, X: pd.DataFrame, y: Any) -> "MccStoppedLightGBM":
        self.classes_ = np.unique(y)
        X_train, X_test, y_train, y_test = train_test_split(
            X, pd.Series(np.asarray(y)), shuffle=True, random_state=self.valid_seed)
        params = {**LGB_PARAMS, "seed": self.random_state, "max_depth": self.max_depth,
                  "min_data_in_leaf": self.min_data_in_leaf, "num_threads": N_JOBS}
        lgb_train = lgb.Dataset(X_train, y_train)
        lgb_eval = lgb.Dataset(X_test, y_test, reference=lgb_train)
        self.booster_ = lgb.train(params, lgb_train, valid_sets=[lgb_eval, lgb_train],
                                  valid_names=['eval', 'train'], num_boost_round=200, feval=_mcc)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        positive = self.booster_.predict(X, num_iteration=self.booster_.best_iteration)
        return np.column_stack([1 - positive, positive])

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.classes_[(self.predict_proba(X)[:, 1] >= 0.5).astype(int)]


def _columns_for(stem: str, columns: list[str], ids: set[int], dtype: Any = None) -> pd.DataFrame:
    path = frame_cli.DATA_DIR / COMPETITION / f"data/{stem}.csv.zip"
    parts = [chunk[chunk['Id'].isin(ids)]
             for chunk in pd.read_csv(path, usecols=['Id', *columns], dtype=dtype, chunksize=CHUNKSIZE)]
    return pd.concat(parts).set_index('Id')


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    ids = set(frame['Id'])
    side = pd.concat([_columns_for("train_categorical", CAT_COLS, ids, dtype={c: str for c in CAT_COLS}),
                      _columns_for("train_date", DATE_COLS, ids)], axis=1)
    frame = pd.concat([frame, side.reindex(frame['Id'].to_numpy()).reset_index(drop=True)], axis=1)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    return Pipeline([("encode", Station32Codes()), ("model", MccStoppedLightGBM())])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    train, held = frame.loc[~test], frame.loc[test]
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    pipeline.fit(train.drop(columns=[TARGET]), train[TARGET].to_numpy())
    probabilities = pipeline.predict_proba(held.drop(columns=[TARGET]))[:, 1]
    metric = roc_auc_score(held[TARGET], probabilities)
    labels = kaggle.labels_at_share(probabilities, float(train[TARGET].mean()))
    return RunResult(float(metric), held.index.to_numpy(), labels)
