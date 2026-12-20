"""CES adapter: Kaggle kernel ogrellier/xgb-classifier-upsampling-lb-0-283 (E70, 01.11.2026).

porto-seguro-safe-driver-prediction: whether a driver files a claim next year. The
script's XGBoost model re-expressed as a scikit-learn Pipeline; the script is not
executed. Line numbers are those of xgb-classifier-upsampling-lb-0-283.py.

  combine  — the 35 columns of the author's list (lines 103–139) and two combinations,
             ps_reg_01 with ps_car_02_cat and with ps_car_04_cat: the str() of both
             values joined by "_", label encoded over train and test rows together
             (lines 141–162). Like the author's lbl.fit on train + test, it is fitted
             on every row at once: run passes the training part and the holdout.
             "-1" stays a value, as the author reads the CSV without na_values (lines 97–98).
  encode   — every column with "_cat" in its name (the two combinations too, line 164)
             gets "<col>_avg", its smoothed target mean (min_samples_leaf 200,
             smoothing 10, unseen values the prior; lines 51–93, 166–172), fitted on
             the whole training part before the folds, as the author fits it on the
             whole of train.csv and applies it to test.csv.
  model    — the mean probability of five XGBClassifier (200 trees, max_depth 4,
             binary:logistic, learning_rate 0.1, subsample 0.8, colsample_bytree 0.8,
             gamma 1, reg_alpha 0, reg_lambda 1; lines 174–197), one per fold of
             StratifiedKFold(5, shuffle, random_state 15) (lines 176, 184). In each
             fold the positive rows are added a second time and the rows shuffled from
             numpy's generator seeded with 0 (lines 182, 198–211); the fold's model
             predicts with its first best_round trees, best_round the argmax of the
             author's gini on the fold's validation rows over the 200 rounds (lines
             21–44, 213–230; xgboost counts trees from one, so best_round trees stop one
             short of the best round, and 0 means every tree — both kept).
             random_state moves all three seeds together: the folds 15 + r, the shuffle
             0 + r and xgboost's 0 + r; r = 0 is the author's run.

Not carried over: the out-of-fold predictions, their gini and the printing of fold
scores, mean evaluation curve and feature importances (lines 219–220, 228, 232–254;
they only report), the gini of the fold's upsampled training rows (eval_set first entry, line 214; printed
nowhere and not used), numba's @jit on eval_gini (line 21; numba is not in the environment,
and the same loop gives the same numbers without compiling it), the noise of target_encode
(noise_level 0 multiplies by one, lines 47–48; its draws come before np.random.seed(0)) and
the submission file (lines 256–258).

Behaviour on today's libraries (20.10/7), the same as the E71 check gives the original:
xgboost takes the metric on the estimator and hands it (y_true, y_pred); ntree_limit is
iteration_range=(0, best_round), where (0, 0) also means every tree; nthread is n_jobs.
The author's xgboost version is not recorded; its defaults are not reproduced.

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
ROC AUC (the competition's normalized gini is 2·AUC − 1), predictions are labels at the
training part's class share (20.10/5).

Data: the competition's training frame as check-data built it (E65), cached as
<data_dir>/frame.parquet on first load.
"""

import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBClassifier

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "ogrellier/xgb-classifier-upsampling-lb-0-283"
COMPETITION = "porto-seguro-safe-driver-prediction"
TASK = "binary"
TARGET = "target"
METRIC = "roc_auc"
MSS_COLUMNS = ("ps_car_11_cat", "ps_calc_02", "ps_car_12")  # 20.10/4
# The xgboost settings live inside the fold wrapper; mpfi moves them by name (PPS).
MODEL_PARAMS = ("max_depth", "learning_rate")
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))

FEATURES = [
    "ps_car_13", "ps_reg_03", "ps_ind_05_cat", "ps_ind_03", "ps_ind_15", "ps_reg_02",
    "ps_car_14", "ps_car_12", "ps_car_01_cat", "ps_car_07_cat", "ps_ind_17_bin",
    "ps_car_03_cat", "ps_reg_01", "ps_car_15", "ps_ind_01", "ps_ind_16_bin", "ps_ind_07_bin",
    "ps_car_06_cat", "ps_car_04_cat", "ps_ind_06_bin", "ps_car_09_cat", "ps_car_02_cat",
    "ps_ind_02_cat", "ps_car_11", "ps_car_05_cat", "ps_calc_09", "ps_calc_05", "ps_ind_08_bin",
    "ps_car_08_cat", "ps_ind_09_bin", "ps_ind_04_cat", "ps_ind_18_bin", "ps_ind_12_bin",
    "ps_ind_14", "ps_car_11_cat",
]
COMBS = [("ps_reg_01", "ps_car_02_cat"), ("ps_reg_01", "ps_car_04_cat")]


def _joined(X: pd.DataFrame, f1: str, f2: str) -> pd.Series:
    return X[f1].apply(lambda x: str(x)) + "_" + X[f2].apply(lambda x: str(x))


class Combine(BaseEstimator, TransformerMixin):
    """Lines 141–162: the author's columns and two label-encoded combinations."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "Combine":
        self.encoders_ = {
            f"{f1}_plus_{f2}": LabelEncoder().fit(list(_joined(X, f1, f2))) for f1, f2 in COMBS
        }
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = X.copy()
        for f1, f2 in COMBS:
            name = f"{f1}_plus_{f2}"
            out[name] = self.encoders_[name].transform(list(_joined(X, f1, f2)))
        return out[FEATURES + list(self.encoders_)]


class TargetEncode(BaseEstimator, TransformerMixin):
    """Lines 51–93 and 164–172: smoothed target means of the "_cat" columns."""

    def __init__(self, min_samples_leaf: int = 200, smoothing: float = 10) -> None:
        self.min_samples_leaf = min_samples_leaf
        self.smoothing = smoothing

    def fit(self, X: pd.DataFrame, y: Any) -> "TargetEncode":
        target = pd.Series(np.asarray(y), index=X.index, name=TARGET)
        self.prior_ = float(target.mean())
        self.averages_ = {}
        for f in [c for c in X.columns if "_cat" in c]:
            temp = pd.concat([X[f], target], axis=1)
            averages = temp.groupby(by=f)[TARGET].agg(["mean", "count"])
            smooth = 1 / (1 + np.exp(-(averages["count"] - self.min_samples_leaf) / self.smoothing))
            averages[TARGET] = self.prior_ * (1 - smooth) + averages["mean"] * smooth
            averages = averages.drop(["mean", "count"], axis=1)
            self.averages_[f] = averages.reset_index().rename(
                columns={"index": TARGET, TARGET: "average"}
            )
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        for f, averages in self.averages_.items():
            out = pd.merge(X[f].to_frame(f), averages, on=f, how="left")["average"]
            out = out.rename(f + "_mean").fillna(self.prior_)
            out.index = X.index
            X[f + "_avg"] = out
        return X


def eval_gini(y_true: Any, y_prob: Any) -> float:
    """Lines 21–39, the author's gini (by CPMP), without numba's @jit."""
    y_true = np.asarray(y_true)
    y_true = y_true[np.argsort(y_prob)]
    ntrue = 0
    gini = 0
    delta = 0
    n = len(y_true)
    for i in range(n - 1, -1, -1):
        y_i = y_true[i]
        ntrue += y_i
        gini += y_i * delta
        delta += 1 - y_i
    gini = 1 - 2 * gini / (ntrue * (n - ntrue))
    return float(gini)


def gini(y_true: Any, y_pred: Any) -> float:
    return eval_gini(y_true, y_pred)


class UpsampledFoldXGB(ClassifierMixin, BaseEstimator):
    """Lines 174–230: an upsampled XGBoost per stratified fold, cut at its best round."""

    def __init__(self, n_splits: int = 5, n_estimators: int = 200, max_depth: int = 4,
                 learning_rate: float = 0.1, subsample: float = 0.8,
                 colsample_bytree: float = 0.8, gamma: float = 1, reg_alpha: float = 0,
                 reg_lambda: float = 1, random_state: int = 0) -> None:
        self.n_splits = n_splits
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.subsample = subsample
        self.colsample_bytree = colsample_bytree
        self.gamma = gamma
        self.reg_alpha = reg_alpha
        self.reg_lambda = reg_lambda
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y: Any) -> "UpsampledFoldXGB":
        target = pd.Series(np.asarray(y), index=X.index)
        self.classes_ = np.unique(target)
        folds = StratifiedKFold(n_splits=self.n_splits, shuffle=True,
                                random_state=15 + self.random_state)
        rng = np.random.RandomState(self.random_state)
        self.folds_ = []
        for trn_idx, val_idx in folds.split(target, target):
            trn_dat, trn_tgt = X.iloc[trn_idx], target.iloc[trn_idx]
            val_dat, val_tgt = X.iloc[val_idx], target.iloc[val_idx]
            clf = XGBClassifier(n_estimators=self.n_estimators, max_depth=self.max_depth,
                                objective="binary:logistic", learning_rate=self.learning_rate,
                                subsample=self.subsample, colsample_bytree=self.colsample_bytree,
                                gamma=self.gamma, reg_alpha=self.reg_alpha,
                                reg_lambda=self.reg_lambda, n_jobs=N_JOBS,
                                random_state=self.random_state, eval_metric=gini)
            pos = pd.Series(trn_tgt == 1)
            trn_dat = pd.concat([trn_dat, trn_dat.loc[pos]], axis=0)
            trn_tgt = pd.concat([trn_tgt, trn_tgt.loc[pos]], axis=0)
            idx = np.arange(len(trn_dat))
            rng.shuffle(idx)
            trn_dat, trn_tgt = trn_dat.iloc[idx], trn_tgt.iloc[idx]
            clf.fit(trn_dat, trn_tgt, eval_set=[(val_dat, val_tgt)], verbose=False)
            evals = np.asarray(clf.evals_result_["validation_0"]["gini"])
            best_round = int(np.argsort(evals)[::-1][0])
            self.folds_.append((clf, best_round))
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        positive = np.zeros(len(X))
        for clf, best_round in self.folds_:
            positive += clf.predict_proba(X, iteration_range=(0, best_round))[:, 1] / self.n_splits
        return np.column_stack([1 - positive, positive])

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
    return Pipeline([("combine", Combine()), ("encode", TargetEncode()),
                     ("model", UpsampledFoldXGB())])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    train, held = frame.loc[~test], frame.loc[test]
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    combine, rest = pipeline[:1], pipeline[1:]
    features = combine.fit_transform(pd.concat([train, held]).drop(columns=[TARGET]))
    rest.fit(features.iloc[:len(train)], train[TARGET].to_numpy())
    probabilities = rest.predict_proba(features.iloc[len(train):])[:, 1]
    metric = roc_auc_score(held[TARGET], probabilities)
    labels = kaggle.labels_at_share(probabilities, float(train[TARGET].mean()))
    return RunResult(float(metric), held.index.to_numpy(), labels)
