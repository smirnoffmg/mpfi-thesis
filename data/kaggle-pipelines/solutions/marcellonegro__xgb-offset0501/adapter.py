"""CES adapter: Kaggle kernel marcellonegro/xgb-offset0501 (E70, 03.11.2026).

prudential-life-insurance-assessment: the risk class of a life insurance applicant. The
script's single model — an XGBoost regression on the class number, cut into classes by
per-bin offsets — re-expressed as a scikit-learn Pipeline; the script is not executed.
Line numbers are those of original/xgb-offset0501.py.

  prepare — over training and test rows together, as the author appends them (line 44):
            Product_Info_2_char and Product_Info_2_num, the second and third characters
            of Product_Info_2 (lines 47–48); the three columns as pd.factorize codes in
            order of appearance (lines 51–53); every gap -1 (line 58); the column
            `Split` = np.random.randint(5) per row (line 64), which the author never
            drops, so the model sees it as a feature; Id and Product_Info_2 go (lines 35,
            71), its two parts stay. The author's numpy is unseeded, so his own runs
            differ in `Split`; here it is drawn from RandomState(model seed) (01.11 (a)).
  model   — xgb.train, objective reg:linear (now reg:squarederror), eta 0.055,
            min_child_weight 50, subsample 0.5, colsample_bytree 0.3, max_depth 7,
            450 rounds (lines 14–26, 36, 79); predictions with ntree_limit =
            best_iteration, which without early stopping the author's xgboost set to
            nboost − 1 (0.4a30 training.py, line 150), so 449 of the 450 trees (lines 82,
            84); clipped to [−0.99, 8.99] (lines 85–86); eight offsets, one per bin
            int(prediction) = 0..7, each fitted by fmin_powell from −0.5 on the training
            rows' own predictions to maximise the kappa of eval_wrapper (lines 7–12,
            28–32, 89–93; the offsets of earlier bins stay applied while later ones are
            fitted, as the author's shared array does); then the offsets added to the
            test bins, rounded and clipped to 1..8 (lines 96–100). Kappa is ml_metrics'
            quadratic_weighted_kappa, copied below (ml_metrics 0.1.4 does not install on
            Python 3.12: its setup uses use_2to3).

Like the author's concatenation, prepare is fitted on every row at once: the training
part first, the holdout after; the model sees the training part. No holdout label
reaches it: the author's split by Response (lines 67–68) is the run's holdout.

Not carried over: the parameter and training-score prints (lines 76, 83) and the
submission file (lines 102–104).

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
quadratic weighted kappa (the competition's), predictions are the classes.
"""

import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.optimize import fmin_powell
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin
from sklearn.metrics import cohen_kappa_score
from sklearn.pipeline import Pipeline

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "marcellonegro/xgb-offset0501"
COMPETITION = "prudential-life-insurance-assessment"
TASK = "ordinal"
TARGET = "Response"
METRIC = "quadratic_kappa"
MSS_COLUMNS = ("BMI", "Wt", "Medical_History_15")  # 20.10/4
# The booster's settings live inside the offset wrapper; mpfi moves them by name (PPS).
MODEL_PARAMS = ("max_depth", "min_child_weight")
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))
NUM_CLASSES = 8
NUM_ROUNDS = 450
COLUMNS_TO_DROP = ["Id", "Product_Info_2"]


def confusion_matrix(rater_a: Any, rater_b: Any, min_rating: Any = None, max_rating: Any = None) -> list[list[int]]:
    assert len(rater_a) == len(rater_b)
    num_ratings = int(max_rating - min_rating + 1)
    conf_mat = [[0 for i in range(num_ratings)] for j in range(num_ratings)]
    for a, b in zip(rater_a, rater_b):
        conf_mat[a - min_rating][b - min_rating] += 1
    return conf_mat


def histogram(ratings: Any, min_rating: Any = None, max_rating: Any = None) -> list[int]:
    num_ratings = int(max_rating - min_rating + 1)
    hist_ratings = [0 for x in range(num_ratings)]
    for r in ratings:
        hist_ratings[r - min_rating] += 1
    return hist_ratings


def quadratic_weighted_kappa(rater_a: Any, rater_b: Any) -> float:
    """ml_metrics 0.1.4, as written (min and max taken from both raters)."""
    rater_a = np.array(rater_a, dtype=int)
    rater_b = np.array(rater_b, dtype=int)
    assert len(rater_a) == len(rater_b)
    min_rating = min(min(rater_a), min(rater_b))
    max_rating = max(max(rater_a), max(rater_b))
    conf_mat = confusion_matrix(rater_a, rater_b, min_rating, max_rating)
    num_ratings = len(conf_mat)
    num_scored_items = float(len(rater_a))
    hist_rater_a = histogram(rater_a, min_rating, max_rating)
    hist_rater_b = histogram(rater_b, min_rating, max_rating)
    numerator = 0.0
    denominator = 0.0
    for i in range(num_ratings):
        for j in range(num_ratings):
            expected_count = hist_rater_a[i] * hist_rater_b[j] / num_scored_items
            d = pow(i - j, 2.0) / pow(num_ratings - 1, 2.0)
            numerator += d * conf_mat[i][j] / num_scored_items
            denominator += d * expected_count / num_scored_items
    return 1.0 - numerator / denominator


def eval_wrapper(yhat: Any, y: Any) -> float:
    y = np.array(y).astype(int)
    yhat = np.clip(np.round(np.array(yhat)), np.min(y), np.max(y)).astype(int)
    return quadratic_weighted_kappa(yhat, y)


def apply_offset(data: np.ndarray, bin_offset: Any, sv: int) -> float:
    data[1, data[0].astype(int) == sv] = data[0, data[0].astype(int) == sv] + bin_offset
    return eval_wrapper(data[1], data[2])


class AuthorPrepare(BaseEstimator, TransformerMixin):
    """Lines 44–64 over the rows it is given: Product_Info_2 parts, factorize, gaps -1, `Split`."""

    def __init__(self, random_state: int = 0) -> None:
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorPrepare":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()
        df['Product_Info_2_char'] = df.Product_Info_2.str[1]
        df['Product_Info_2_num'] = df.Product_Info_2.str[2]
        df['Product_Info_2'] = pd.factorize(df['Product_Info_2'])[0]
        df['Product_Info_2_char'] = pd.factorize(df['Product_Info_2_char'])[0]
        df['Product_Info_2_num'] = pd.factorize(df['Product_Info_2_num'])[0]
        df = df.fillna(-1)
        df['Split'] = np.random.RandomState(self.random_state).randint(5, size=df.shape[0])
        return df.drop(columns=COLUMNS_TO_DROP, errors="ignore")


class OffsetXGB(RegressorMixin, BaseEstimator):
    """Lines 71–100: the booster, then eight bin offsets fitted on its training predictions."""

    def __init__(self, eta: float = 0.055, min_child_weight: float = 50, subsample: float = 0.5,
                 colsample_bytree: float = 0.30, max_depth: int = 7,
                 num_rounds: int = NUM_ROUNDS, random_state: int = 0) -> None:
        self.eta = eta
        self.min_child_weight = min_child_weight
        self.subsample = subsample
        self.colsample_bytree = colsample_bytree
        self.max_depth = max_depth
        self.num_rounds = num_rounds
        self.random_state = random_state

    def _raw(self, X: pd.DataFrame) -> np.ndarray:
        # xgboost 0.4a30 set best_iteration = nboost - 1 without early stopping.
        limit = self.booster_.num_boosted_rounds() - 1
        preds = self.booster_.predict(xgb.DMatrix(X), iteration_range=(0, limit))
        return np.clip(preds, -0.99, 8.99)

    def fit(self, X: pd.DataFrame, y: Any) -> "OffsetXGB":
        y = np.asarray(y)
        params = {"objective": "reg:squarederror", "eta": self.eta,
                  "min_child_weight": self.min_child_weight, "subsample": self.subsample,
                  "colsample_bytree": self.colsample_bytree, "max_depth": self.max_depth,
                  "seed": self.random_state, "nthread": N_JOBS}
        self.booster_ = xgb.train(list(params.items()), xgb.DMatrix(X, y), self.num_rounds)
        train_preds = self._raw(X)
        offsets = np.ones(NUM_CLASSES) * -0.5
        offset_train_preds = np.vstack((train_preds, train_preds, y))
        for j in range(NUM_CLASSES):
            def train_offset(x: Any, j: int = j) -> float:
                return -apply_offset(offset_train_preds, x, j)
            offsets[j] = np.asarray(fmin_powell(train_offset, offsets[j], disp=False)).item()
        self.offsets_ = offsets
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        preds = self._raw(X)
        data = np.vstack((preds, preds))
        for j in range(NUM_CLASSES):
            data[1, data[0].astype(int) == j] = data[0, data[0].astype(int) == j] + self.offsets_[j]
        return np.round(np.clip(data[1], 1, 8)).astype(int)


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    return Pipeline([("prepare", AuthorPrepare()), ("model", OffsetXGB())])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    train, held = frame.loc[~test], frame.loc[test]
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    model = pipeline.steps[-1][1]
    features = pd.concat([train, held]).drop(columns=[TARGET])
    if len(pipeline.steps) > 1:
        features = pipeline[:-1].fit_transform(features)
    model.fit(features.iloc[:len(train)], train[TARGET].to_numpy())
    predicted = model.predict(features.iloc[len(train):])
    metric = cohen_kappa_score(held[TARGET], predicted, weights="quadratic")
    return RunResult(float(metric), held.index.to_numpy(), predicted)
