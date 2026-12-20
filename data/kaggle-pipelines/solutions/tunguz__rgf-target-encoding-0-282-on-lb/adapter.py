"""CES adapter: Kaggle kernel tunguz/rgf-target-encoding-0-282-on-lb (E70, 31.10.2026).

porto-seguro-safe-driver-prediction: whether a driver files a claim next year. The
script's RGF model re-expressed as a scikit-learn Pipeline; the script is not executed.
Line numbers are those of rgf-target-encoding-0-282-on-lb.py.

  frame    — "-1" read as a gap in every column (line 102, na_values="-1"), done once in
             load_frame over the whole table, as the author's train.csv and test.csv
             both carried gaps in ps_car_02_cat (so both read it as float).
  combine  — the 34 columns of olivier's list (lines 105–141) and two combinations,
             ps_reg_01 with ps_car_02_cat and with ps_car_04_cat: the str() of both
             values joined by "_", label encoded over train and test rows together
             (lines 143–170). Like the author's lbl.fit on train + test, it is fitted
             on every row at once: run passes the training part and the holdout.
  model    — the mean probability of five RGFClassifier (max_leaf 1000, algorithm RGF,
             loss Log, l2 0.01, sl2 0.01, normalize False, min_samples_leaf 10,
             opt_interval 100, learning_rate 0.5, calc_prob sigmoid, memory_policy
             generous; lines 186–204), one per fold of KFold(5, shuffle, random_state 1)
             (lines 179–180, 217–260). In each fold every column with "_cat" in its
             name (the two combinations too, line 172) gets "<col>_avg", its smoothed
             target mean on the fold's training rows (min_samples_leaf 200, smoothing
             10, gaps and unseen values the prior; lines 49–99, 226–235); gaps are then
             filled with the fold training rows' column means, and in the predicted
             rows with the predicted rows' own means (lines 237–239, X_test.fillna
             (X_test.mean())). random_state is the KFold seed: RGF itself draws nothing.

Not carried over: the out-of-fold predictions of the five validation folds, their gini
and rgf_valid.csv (lines 205, 238, 247–248, 262–269; stacking material, not the
submission), the gini helpers (lines 18–42), the noise of target_encode (noise_level 0
multiplies by one, line 99; np.random.seed(0) at line 181 feeds only it), the clean-up
of /tmp/rgf (lines 207–212) and the submission file (lines 271–275).

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
ROC AUC (the competition's normalized gini is 2·AUC − 1), predictions are labels at the
training part's class share (20.10/5).

Data: the competition's training frame as check-data built it (E65), "-1" as gaps,
cached as <data_dir>/frame.parquet on first load.
"""

import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from rgf.sklearn import RGFClassifier
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "tunguz/rgf-target-encoding-0-282-on-lb"
COMPETITION = "porto-seguro-safe-driver-prediction"
TASK = "binary"
TARGET = "target"
METRIC = "roc_auc"
MSS_COLUMNS = ("ps_car_11_cat", "ps_calc_02", "ps_car_12")  # 20.10/4
# The RGF settings live inside the fold wrapper; mpfi moves them by name (PPS).
MODEL_PARAMS = ("max_leaf", "min_samples_leaf")
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))

FEATURES = [
    "ps_car_13", "ps_reg_03", "ps_ind_05_cat", "ps_ind_03", "ps_ind_15", "ps_reg_02",
    "ps_car_14", "ps_car_12", "ps_car_01_cat", "ps_car_07_cat", "ps_ind_17_bin",
    "ps_car_03_cat", "ps_reg_01", "ps_car_15", "ps_ind_01", "ps_ind_16_bin", "ps_ind_07_bin",
    "ps_car_06_cat", "ps_car_04_cat", "ps_ind_06_bin", "ps_car_09_cat", "ps_car_02_cat",
    "ps_ind_02_cat", "ps_car_11", "ps_car_05_cat", "ps_calc_09", "ps_calc_05", "ps_ind_08_bin",
    "ps_car_08_cat", "ps_ind_09_bin", "ps_ind_04_cat", "ps_ind_18_bin", "ps_ind_12_bin",
    "ps_ind_14",
]
COMBS = [("ps_reg_01", "ps_car_02_cat"), ("ps_reg_01", "ps_car_04_cat")]


class Combine(BaseEstimator, TransformerMixin):
    """Lines 143–170: the author's columns and two label-encoded combinations."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "Combine":
        self.encoders_ = {}
        for f1, f2 in COMBS:
            self.encoders_[f"{f1}_plus_{f2}"] = LabelEncoder().fit(list(_joined(X, f1, f2)))
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = X.copy()
        for f1, f2 in COMBS:
            name = f"{f1}_plus_{f2}"
            out[name] = self.encoders_[name].transform(list(_joined(X, f1, f2)))
        return out[FEATURES + list(self.encoders_)]


def _joined(X: pd.DataFrame, f1: str, f2: str) -> pd.Series:
    return X[f1].apply(lambda x: str(x)) + "_" + X[f2].apply(lambda x: str(x))


def _averages(trn: pd.Series, target: pd.Series, min_samples_leaf: int, smoothing: float) -> tuple[pd.DataFrame, float]:
    temp = pd.concat([trn, target], axis=1)
    averages = temp.groupby(by=trn.name)[target.name].agg(["mean", "count"])
    smooth = 1 / (1 + np.exp(-(averages["count"] - min_samples_leaf) / smoothing))
    prior = float(target.mean())
    averages[target.name] = prior * (1 - smooth) + averages["mean"] * smooth
    averages = averages.drop(["mean", "count"], axis=1)
    return averages.reset_index().rename(columns={"index": target.name, target.name: "average"}), prior


def _apply(series: pd.Series, averages: pd.DataFrame, prior: float) -> pd.Series:
    out = pd.merge(series.to_frame(series.name), averages, on=series.name, how="left")["average"].fillna(prior)
    out.index = series.index
    return out


class FoldRGF(ClassifierMixin, BaseEstimator):
    """Lines 172–260: a target-encoded RGF per KFold fold, test probabilities averaged."""

    def __init__(self, n_splits: int = 5, random_state: int = 1, max_leaf: int = 1000,
                 min_samples_leaf: int = 10, l2: float = 0.01, learning_rate: float = 0.5,
                 te_min_samples_leaf: int = 200, te_smoothing: float = 10) -> None:
        self.n_splits = n_splits
        self.random_state = random_state
        self.max_leaf = max_leaf
        self.min_samples_leaf = min_samples_leaf
        self.l2 = l2
        self.learning_rate = learning_rate
        self.te_min_samples_leaf = te_min_samples_leaf
        self.te_smoothing = te_smoothing

    def _encode(self, X: pd.DataFrame, encodings: dict[str, tuple[pd.DataFrame, float]]) -> pd.DataFrame:
        X = X.copy()
        for f, (averages, prior) in encodings.items():
            X[f + "_avg"] = _apply(X[f], averages, prior)
        return X.fillna(X.mean())

    def fit(self, X: pd.DataFrame, y: Any) -> "FoldRGF":
        y = pd.Series(np.asarray(y), index=X.index, name=TARGET)
        self.classes_ = np.unique(y)
        cats = [f for f in X.columns if "_cat" in f]
        kf = KFold(n_splits=self.n_splits, random_state=self.random_state, shuffle=True)
        self.folds_ = []
        for train_index, _ in kf.split(X):
            X_train, y_train = X.iloc[train_index, :], y.iloc[train_index]
            encodings = {
                f: _averages(X_train[f], y_train, self.te_min_samples_leaf, self.te_smoothing)
                for f in cats
            }
            model = RGFClassifier(
                max_leaf=self.max_leaf, algorithm="RGF", loss="Log", l2=self.l2, sl2=self.l2,
                normalize=False, min_samples_leaf=self.min_samples_leaf, n_iter=None,
                opt_interval=100, learning_rate=self.learning_rate, calc_prob="sigmoid",
                n_jobs=N_JOBS, memory_policy="generous", verbose=0,
            )
            model.fit(self._encode(X_train, encodings), y_train)
            self.folds_.append((encodings, model))
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        positive = 0
        for encodings, model in self.folds_:
            positive += model.predict_proba(self._encode(X, encodings))[:, 1]
        positive /= len(self.folds_)
        return np.column_stack([1 - positive, positive])

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.classes_[(self.predict_proba(X)[:, 1] >= 0.5).astype(int)]


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    frame = frame.replace(-1, np.nan)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    return Pipeline([("combine", Combine()), ("model", FoldRGF())])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    train, held = frame.loc[~test], frame.loc[test]
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    prepare, model = pipeline[:-1], pipeline.steps[-1][1]
    features = prepare.fit_transform(pd.concat([train, held]).drop(columns=[TARGET]))
    model.fit(features.iloc[:len(train)], train[TARGET].to_numpy())
    probabilities = model.predict_proba(features.iloc[len(train):])[:, 1]
    metric = roc_auc_score(held[TARGET], probabilities)
    labels = kaggle.labels_at_share(probabilities, float(train[TARGET].mean()))
    return RunResult(float(metric), held.index.to_numpy(), labels)
