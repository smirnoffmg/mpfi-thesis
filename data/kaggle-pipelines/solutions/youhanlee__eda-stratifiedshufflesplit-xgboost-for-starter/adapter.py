"""CES adapter: Kaggle kernel youhanlee/eda-stratifiedshufflesplit-xgboost-for-starter (E70, 02.11.2026).

porto-seguro-safe-driver-prediction: whether a driver files a claim within a year. The
notebook's mean of three XGBoost boosters over stratified shuffle splits re-expressed as a
scikit-learn Pipeline; the notebook is not executed. Cell numbers are those of the .ipynb.

  fill    — cells 18–20, 35–38: -1 is a gap in every column; each column that has a gap
            in the part is filled — "cat"/"bin" columns and the author's ordinal list
            (cell 35) with their most frequent value, the continuous list with the median.
            The author fills train and test each from its own statistics (cells 36, 37),
            so the step is stateless: the training part from the training part, the
            holdout from the holdout.
  onehot  — cells 24, 44–45, 51: every column with "cat" (and no "bin") in its name is
            replaced by pd.get_dummies of it, appended at the end, within each part apart
            (cell 45 encodes train and test separately; the columns line up by position,
            as in the author's `.values`); id dropped; the features go on as one matrix.
  model   — cells 47, 49–50, 57: StratifiedShuffleSplit(n_splits 3, test_size 0.5,
            random_state 1989) of the rows it is trained on; on each split an XGBoost
            booster (no objective, so xgboost's default squared error on the 0/1 target;
            eta 0.025, max_depth 7, min_child_weight 10, max_delta_step 1.8,
            colsample_bytree 0.4, subsample 0.8, gamma 0.65; `num_boost_round` 700 sits in
            the params dict, where xgb.train ignores it) trained for up to 2000 rounds,
            stopping after 100 rounds without a better normalized Gini (`gini_xgb`,
            maximize) on the other half. `model.predict` uses every tree built, the 100
            past the best included, as in the author's xgboost. The score is the sum of the
            three predictions, each divided by 3, starting from integer zeros (cell 52).

Seeds: StratifiedShuffleSplit keeps the author's 1989. xgb.train gets no seed from the
author, so xgboost's default 0 applies; `seed` = random_state, and random_state 0 is the
author's run. np.random.seed(1989) (cell 6) reaches nothing the model uses.

Behaviour on today's libraries (20.10/7), the same as the E71 check gives the original:
pandas 3 ignores `df[col].fillna(..., inplace=True)` on a column (copy-on-write), so the
fill is an assignment, which is what the author's pandas did; get_dummies gives bool
columns and `.values` an object matrix, which xgboost reads as the same 0/1 numbers;
`np.float` → float; xgboost takes the watchlist as `evals=` and the Gini as
`custom_metric`.

The author never imports StratifiedShuffleSplit (cell 49 uses it); the notebook as
written stops there with NameError. The class is the one cell 48 links to
(sklearn.model_selection); the import is added to the original for E71.

Not carried over: the data checks and info prints (cells 7–9, 15, 21), the plots
(cells 12, 18–19, 26–29, 32, 40–41: missingno matrices and histograms), the split prints
(cells 53–55), the submission file (cell 58, commented out by the author).

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
ROC AUC (the competition's normalized Gini is 2·AUC − 1), predictions are labels at the
training part's class share (20.10/5).

Data: the competition's training frame as check-data built it (E65), "-1" kept as in
the file (the fill step turns it into gaps), cached as <data_dir>/frame.parquet on first
load.
"""

import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.pipeline import Pipeline

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "youhanlee/eda-stratifiedshufflesplit-xgboost-for-starter"
COMPETITION = "porto-seguro-safe-driver-prediction"
TASK = "binary"
TARGET = "target"
METRIC = "roc_auc"
MSS_COLUMNS = ("ps_car_11_cat", "ps_calc_02", "ps_car_12")  # 20.10/4
# The booster's settings live inside the split wrapper; mpfi moves them by name (PPS).
MODEL_PARAMS = ("max_depth", "min_child_weight")
SPLIT_SEED = kaggle.SPLIT_SEED
KEY = "id"

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))

ORDINAL = ['ps_ind_01', 'ps_ind_03', 'ps_ind_14', 'ps_ind_15', 'ps_reg_01',
           'ps_reg_02', 'ps_car_11', 'ps_calc_01', 'ps_calc_02', 'ps_calc_03',
           'ps_calc_04', 'ps_calc_05', 'ps_calc_06', 'ps_calc_07', 'ps_calc_08',
           'ps_calc_09', 'ps_calc_10', 'ps_calc_11', 'ps_calc_12', 'ps_calc_13',
           'ps_calc_14']
CONTINUOUS = ['ps_reg_03', 'ps_car_12', 'ps_car_13', 'ps_car_14', 'ps_car_15']
PARAMS = {'max_delta_step': 1.8, 'colsample_bytree': 0.4, 'subsample': 0.8, 'eta': 0.025,
          'gamma': 0.65, 'num_boost_round': 700}


def gini(actual: Any, pred: Any) -> float:
    rows = np.asarray(np.c_[actual, pred, np.arange(len(actual))], dtype=float)
    rows = rows[np.lexsort((rows[:, 2], -1 * rows[:, 1]))]
    gini_sum = rows[:, 0].cumsum().sum() / rows[:, 0].sum()
    gini_sum -= (len(actual) + 1) / 2.
    return float(gini_sum / len(actual))


def gini_xgb(preds: np.ndarray, dtrain: xgb.DMatrix) -> tuple[str, float]:
    labels = dtrain.get_label()
    return 'gini', gini(labels, preds) / gini(labels, labels)


def categorical(columns: Any) -> list[str]:
    """Cell 24: a name with 'bin' is binary before it is anything else; id and target are skipped."""
    return [c for c in columns if 'bin' not in c and 'cat' in c]


class FillGaps(BaseEstimator, TransformerMixin):
    """Cells 18–20, 35–38: -1 is a gap, filled from the statistics of the part being filled."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "FillGaps":
        return self

    def __sklearn_is_fitted__(self) -> bool:
        return True

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        gaps = X.replace(-1, np.nan)
        gaps = gaps.loc[:, gaps.isnull().any()]
        for feature in gaps.columns:
            if 'cat' in feature or 'bin' in feature or feature in ORDINAL:
                gaps[feature] = gaps[feature].fillna(gaps[feature].value_counts().idxmax())
            elif feature in CONTINUOUS:
                gaps[feature] = gaps[feature].fillna(gaps[feature].median())
            X[feature] = gaps[feature]
        return X


class OneHot(BaseEstimator, TransformerMixin):
    """Cells 44–45, 51: pd.get_dummies of each categorical column within the part, appended last; no id."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "OneHot":
        return self

    def __sklearn_is_fitted__(self) -> bool:
        return True

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X
        for feature in categorical(X.columns):
            dummies = pd.get_dummies(df[feature])
            dummies.columns = ["{}_{}".format(feature, x) for x in dummies.columns]
            df = pd.concat([df.drop(feature, axis=1), dummies], axis=1)
        return df.drop(columns=[KEY], errors="ignore")


class XgbShuffleSplits(ClassifierMixin, BaseEstimator):
    """Cells 49–57: an XGBoost booster per StratifiedShuffleSplit half, each stopping on the other half."""

    def __init__(self, n_split: int = 3, split_seed: int = 1989, max_depth: int = 7,
                 min_child_weight: float = 10.0, random_state: int = 0) -> None:
        self.n_split = n_split
        self.split_seed = split_seed
        self.max_depth = max_depth
        self.min_child_weight = min_child_weight
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y: Any) -> "XgbShuffleSplits":
        X = X.values
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        params = {'min_child_weight': self.min_child_weight, 'max_depth': self.max_depth, **PARAMS,
                  'seed': self.random_state, 'nthread': N_JOBS}
        splits = StratifiedShuffleSplit(n_splits=self.n_split, test_size=0.5, random_state=self.split_seed)
        self.models_ = []
        for train_index, test_index in splits.split(X, y):
            d_train = xgb.DMatrix(X[train_index], y[train_index])
            d_valid = xgb.DMatrix(X[test_index], y[test_index])
            model = xgb.train(params, d_train, 2000, evals=[(d_train, 'train'), (d_valid, 'valid')],
                              early_stopping_rounds=100, custom_metric=gini_xgb, maximize=True,
                              verbose_eval=False)
            self.models_.append(model)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        d_test = xgb.DMatrix(X.values)
        score = np.zeros(len(X), dtype=np.int64)
        for model in self.models_:
            score = score + model.predict(d_test) / self.n_split
        return np.column_stack([1 - score, score])

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.classes_[(self.predict_proba(X)[:, 1] >= 0.5).astype(int)]


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    return Pipeline([("fill", FillGaps()), ("onehot", OneHot()), ("model", XgbShuffleSplits())])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    features = frame.drop(columns=[TARGET])
    pipeline.fit(features.loc[~test], frame.loc[~test, TARGET])
    probabilities = pipeline.predict_proba(features.loc[test])[:, 1]
    metric = roc_auc_score(frame.loc[test, TARGET], probabilities)
    labels = kaggle.labels_at_share(probabilities, float(frame.loc[~test, TARGET].mean()))
    return RunResult(float(metric), frame.index[test].to_numpy(), labels)
