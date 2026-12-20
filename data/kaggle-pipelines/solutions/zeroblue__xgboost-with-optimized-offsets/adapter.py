"""CES adapter: Kaggle kernel zeroblue/xgboost-with-optimized-offsets (E70, 06.11.2026).

prudential-life-insurance-assessment: the risk class (1–8) of a life insurance applicant.
The script's model re-expressed as a scikit-learn Pipeline; the script is not executed.
Line numbers are those of xgboost-with-optimized-offsets.py.

  features — lines 50–69 over training and holdout rows together, the training part
             first, as the author appends test to train (line 51): Product_Info_2's first
             and second character (lines 55–56, a formula from marcellonegro's kernel
             xgb-offset0501, line 53), the three of them as pd.factorize codes over all
             rows (59–61), BMI × Ins_Age (63), the count of Medical_Keyword_ flags (65–66),
             every gap set to −1000 (69); Id dropped (40, 79).
  model    — xgb.train, reg:linear (now reg:squarederror), eta 0.05, min_child_weight 360,
             subsample 0.85, colsample_bytree 0.3, max_depth 7, 720 rounds, −1000 as the
             missing value (lines 14–26, 41–43, 79–89); then the eight class offsets: start
             at (0.1, −1, −2, −1, −0.8, 0.02, 0.8, 1), each prediction shifted by the offset
             of its integer part, then offsets 6, 4, 5, 3 tuned one by one with
             scipy's fmin_powell on the training part's quadratic weighted kappa
             (ml_metrics' function, copied: the package is Python 2 and no longer
             builds; labels clipped to the training range; lines 5, 7–12, 28–37,
             96–105), applied to the holdout and rounded into 1–8 (lines 107–111).

Seeds: the author sets none; xgboost's default seed 0 is replaced by the run's seed
(subsample and colsample draw from it). fmin_powell is deterministic.

Behaviour on today's libraries (20.10/7), the same in the E71 original: xgboost 3 has no
`ntree_limit` and no `best_iteration` without early stopping, so the predictions use all
720 trees; the author's xgboost of 2016 most likely set best_iteration to 719 without
early stopping and predicted with 719 trees (unverified). `DataFrame.append` became
pd.concat; fmin_powell's one-element result is taken with .item() (numpy 2).

Not carried over: the printed train scores (lines 93, 105) and the submission file
(113–115).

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

NAME = "zeroblue/xgboost-with-optimized-offsets"
COMPETITION = "prudential-life-insurance-assessment"
TASK = "ordinal"
TARGET = "Response"
METRIC = "quadratic_kappa"
MSS_COLUMNS = ("BMI", "Wt", "Medical_History_15")  # 20.10/4
# The xgboost settings live inside the wrapper; mpfi moves them by name (PPS).
MODEL_PARAMS = ("max_depth", "min_child_weight")
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))
MISSING = -1000
NUM_ROUNDS = 720
NUM_CLASSES = 8
START_OFFSETS = (0.1, -1, -2, -1, -0.8, 0.02, 0.8, 1)
OPT_ORDER = (6, 4, 5, 3)


# ml_metrics 0.1.4 (sdist sha256 cfd202d4…bd95b) is Python 2 and no longer builds
# (setuptools: "use_2to3 is invalid"); its three functions are copied unchanged.
def confusion_matrix(rater_a: Any, rater_b: Any, min_rating: Any = None, max_rating: Any = None) -> Any:
    assert(len(rater_a) == len(rater_b))
    if min_rating is None:
        min_rating = min(rater_a + rater_b)
    if max_rating is None:
        max_rating = max(rater_a + rater_b)
    num_ratings = int(max_rating - min_rating + 1)
    conf_mat = [[0 for i in range(num_ratings)]
                for j in range(num_ratings)]
    for a, b in zip(rater_a, rater_b):
        conf_mat[a - min_rating][b - min_rating] += 1
    return conf_mat


def histogram(ratings: Any, min_rating: Any = None, max_rating: Any = None) -> Any:
    if min_rating is None:
        min_rating = min(ratings)
    if max_rating is None:
        max_rating = max(ratings)
    num_ratings = int(max_rating - min_rating + 1)
    hist_ratings = [0 for x in range(num_ratings)]
    for r in ratings:
        hist_ratings[r - min_rating] += 1
    return hist_ratings


def quadratic_weighted_kappa(rater_a: Any, rater_b: Any, min_rating: Any = None,
                             max_rating: Any = None) -> float:
    rater_a = np.array(rater_a, dtype=int)
    rater_b = np.array(rater_b, dtype=int)
    assert(len(rater_a) == len(rater_b))
    if min_rating is None:
        min_rating = min(min(rater_a), min(rater_b))
    if max_rating is None:
        max_rating = max(max(rater_a), max(rater_b))
    conf_mat = confusion_matrix(rater_a, rater_b,
                                min_rating, max_rating)
    num_ratings = len(conf_mat)
    num_scored_items = float(len(rater_a))

    hist_rater_a = histogram(rater_a, min_rating, max_rating)
    hist_rater_b = histogram(rater_b, min_rating, max_rating)

    numerator = 0.0
    denominator = 0.0

    for i in range(num_ratings):
        for j in range(num_ratings):
            expected_count = (hist_rater_a[i] * hist_rater_b[j]
                              / num_scored_items)
            d = pow(i - j, 2.0) / pow(num_ratings - 1, 2.0)
            numerator += d * conf_mat[i][j] / num_scored_items
            denominator += d * expected_count / num_scored_items

    return 1.0 - numerator / denominator


def eval_wrapper(yhat: Any, y: Any) -> float:
    y = np.array(y).astype(int)
    yhat = np.clip(np.round(np.array(yhat)), np.min(y), np.max(y)).astype(int)
    return quadratic_weighted_kappa(yhat, y)


def score_offset(data: np.ndarray, bin_offset: Any, sv: int) -> float:
    data[1, data[0].astype(int) == sv] = data[0, data[0].astype(int) == sv] + bin_offset
    return eval_wrapper(data[1], data[2])


def apply_offsets(data: np.ndarray, offsets: np.ndarray) -> np.ndarray:
    for j in range(NUM_CLASSES):
        data[1, data[0].astype(int) == j] = data[0, data[0].astype(int) == j] + offsets[j]
    return data


class AuthorFeatures(BaseEstimator, TransformerMixin):
    """Lines 50–69 on whatever rows it is given; nothing is fitted."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorFeatures":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.drop(columns=["Id"]).copy()
        df["Product_Info_2_char"] = df.Product_Info_2.str[0]
        df["Product_Info_2_num"] = df.Product_Info_2.str[1]
        for column in ("Product_Info_2", "Product_Info_2_char", "Product_Info_2_num"):
            df[column] = pd.factorize(df[column])[0]
        df["BMI_Age"] = df["BMI"] * df["Ins_Age"]
        keywords = df.columns[df.columns.str.startswith("Medical_Keyword_")]
        df["Med_Keywords_Count"] = df[keywords].sum(axis=1)
        return df.fillna(MISSING)


class OffsetXGB(RegressorMixin, BaseEstimator):
    """Lines 79–111: xgb.train regression, then offsets per class tuned on the training part."""

    def __init__(self, max_depth: int = 7, min_child_weight: int = 360,
                 random_state: int = 0) -> None:
        self.max_depth = max_depth
        self.min_child_weight = min_child_weight
        self.random_state = random_state

    def _params(self) -> list[tuple[str, Any]]:
        params = {"objective": "reg:linear", "eta": 0.05,
                  "min_child_weight": self.min_child_weight, "subsample": 0.85,
                  "colsample_bytree": 0.3, "silent": 1, "max_depth": self.max_depth,
                  "seed": self.random_state, "nthread": N_JOBS}
        return list(params.items())

    def fit(self, X: pd.DataFrame, y: Any) -> "OffsetXGB":
        y = np.asarray(y)
        xgtrain = xgb.DMatrix(X, y, missing=MISSING)
        self.booster_ = xgb.train(self._params(), xgtrain, NUM_ROUNDS)
        train_preds = self.booster_.predict(xgtrain)
        offsets = np.array(START_OFFSETS)
        offset_preds = apply_offsets(np.vstack((train_preds, train_preds, y)), offsets)
        for j in OPT_ORDER:
            def train_offset(x: Any, j: int = j) -> float:
                return -score_offset(offset_preds, x, j) * 100
            # numpy 2 refuses a one-element array as an array element (20.10/7).
            offsets[j] = fmin_powell(train_offset, offsets[j], disp=False).item()
        self.offsets_ = offsets
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        test_preds = self.booster_.predict(xgb.DMatrix(X, missing=MISSING))
        data = np.vstack((test_preds, test_preds, np.zeros(len(test_preds))))
        data = apply_offsets(data, self.offsets_)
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
    return Pipeline([("features", AuthorFeatures()), ("model", OffsetXGB())])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    train, held = frame.loc[~test], frame.loc[test]
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    prepare, model = pipeline[:-1], pipeline.steps[-1][1]
    features = prepare.fit_transform(pd.concat([train, held]).drop(columns=[TARGET]))
    model.fit(features.iloc[:len(train)], train[TARGET].to_numpy())
    predicted = model.predict(features.iloc[len(train):])
    metric = cohen_kappa_score(held[TARGET].to_numpy(), predicted, weights="quadratic")
    return RunResult(float(metric), held.index.to_numpy(), predicted)
