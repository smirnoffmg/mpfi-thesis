"""CES adapter: Kaggle kernel kilimnik/testtest (E70 rules, transfer of 04.11.2026).

prudential-life-insurance-assessment: the risk class (1–8) of a life insurance applicant.
The script's model re-expressed as a scikit-learn Pipeline; the script is not executed.
Line numbers are those of original/testtest.py (a copy of marcellonegro's xgb-offset0501,
line 48).

  features — the author's feature code over training and test rows together (lines
             46–65): the two tables appended (line 46), Product_Info_2 split into its
             letter and digit (50–51), the three pd.factorize codes over all rows,
             training part first (54–56), BMI·Ins_Age (58), the count of
             Medical_Keyword_ flags (60–61), every gap filled with -1 (65); Id and the
             three columns of line 35 dropped. Like the author's append, it is fitted on
             every row at once: in `run` the training part first, the holdout after.
             Columns come in sorted order, as the union of the author's pandas left them.
  model    — xgb.train, reg:linear, eta 0.05 for 200 rounds then 0.02 for 500 (lines
             36–39, 83), min_child_weight 240, subsample 1, colsample_bytree 0.67,
             max_depth 6 (14–26); predictions from the first 699 trees (lines 86, 88,
             `ntree_limit=model.best_iteration`), clipped to [-0.99, 8.99] (89–90); one
             offset per integer part 0–7 of the prediction, started at the author's values
             and moved by fmin_powell to the best quadratic weighted kappa (ml_metrics) on
             the training part's own predictions (93–99), applied to the test predictions,
             which are rounded and clipped to 1–8 (102–106). The author sets no seed:
             xgboost's default seed 0; here the run's model seed.

Behaviour on today's libraries (20.10/7), the same as the E71 check gives the original:
`learning_rates` of xgb.train is a LearningRateScheduler callback, shifted by one round (it
sets the rate after a round, the old argument before it, so round i still gets eta_list[i]); `ntree_limit` is
`iteration_range=(0, 699)` — the xgboost of 0.6–1.x set best_iteration to the last round
when there was no early stopping (not run here; xgboost 3.4.1 has no best_iteration
without early stopping); DataFrame.append is pd.concat with sort=True — the pandas of
2015 sorted the union of differing columns (not run here); fmin_powell's one-element
result is taken as a scalar.

Not carried over: the printed training kappa (line 87) and the submission file (108–110).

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
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.metrics import cohen_kappa_score
from sklearn.pipeline import Pipeline

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "kilimnik/testtest"
COMPETITION = "prudential-life-insurance-assessment"
TASK = "ordinal"
TARGET = "Response"
METRIC = "quadratic_kappa"
MSS_COLUMNS = ("BMI", "Wt", "Medical_History_15")  # 20.10/4
# The xgboost settings live inside the wrapper; mpfi moves them by name (PPS).
MODEL_PARAMS = ("max_depth", "min_child_weight")
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))

COLUMNS_TO_DROP = ['Id', 'Medical_History_10', 'Medical_History_24', 'Medical_History_32']
NUM_ROUNDS = 700
NUM_CLASSES = 8
ETA_LIST = [0.05] * 200 + [0.02] * 500
START_OFFSETS = [0.1, -1, -2, -1, -0.8, 0.02, 0.8, 1]


# ml_metrics 0.1.4 (quadratic_weighted_kappa.py), verbatim but for annotations: the package
# no longer builds on Python 3.12, and the offsets are chosen by this exact arithmetic.
def confusion_matrix(rater_a: Any, rater_b: Any, min_rating: Any = None, max_rating: Any = None) -> list[list[int]]:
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


def histogram(ratings: Any, min_rating: Any = None, max_rating: Any = None) -> list[int]:
    if min_rating is None:
        min_rating = min(ratings)
    if max_rating is None:
        max_rating = max(ratings)
    num_ratings = int(max_rating - min_rating + 1)
    hist_ratings = [0 for x in range(num_ratings)]
    for r in ratings:
        hist_ratings[r - min_rating] += 1
    return hist_ratings


def quadratic_weighted_kappa(rater_a: Any, rater_b: Any, min_rating: Any = None, max_rating: Any = None) -> float:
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


def apply_offset(data: np.ndarray, bin_offset: Any, sv: int) -> float:
    data[1, data[0].astype(int) == sv] = data[0, data[0].astype(int) == sv] + bin_offset
    return eval_wrapper(data[1], data[2])


class AuthorFeatures(BaseEstimator, TransformerMixin):
    """Lines 46–65 over the rows it is given, all at once, as the author's appended table."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorFeatures":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        all_data = X.reindex(columns=sorted(X.columns))
        all_data['Product_Info_2_char'] = all_data.Product_Info_2.str[0]
        all_data['Product_Info_2_num'] = all_data.Product_Info_2.str[1]
        all_data['Product_Info_2'] = pd.factorize(all_data['Product_Info_2'])[0]
        all_data['Product_Info_2_char'] = pd.factorize(all_data['Product_Info_2_char'])[0]
        all_data['Product_Info_2_num'] = pd.factorize(all_data['Product_Info_2_num'])[0]
        all_data['BMI_Age'] = all_data['BMI'] * all_data['Ins_Age']
        med_keyword_columns = all_data.columns[all_data.columns.str.startswith('Medical_Keyword_')]
        all_data['Med_Keywords_Count'] = all_data[med_keyword_columns].sum(axis=1)
        all_data = all_data.fillna(-1)
        return all_data.drop(columns=COLUMNS_TO_DROP)


class OffsetBooster(ClassifierMixin, BaseEstimator):
    """Lines 83–106: a linear-objective booster and class offsets fitted on its own predictions."""

    def __init__(self, random_state: int = 0, max_depth: int = 6, min_child_weight: int = 240) -> None:
        self.random_state = random_state
        self.max_depth = max_depth
        self.min_child_weight = min_child_weight

    def _params(self) -> list[tuple[str, Any]]:
        params: dict[str, Any] = {}
        params["objective"] = "reg:linear"
        params["eta"] = 0.05
        params["min_child_weight"] = self.min_child_weight
        params["subsample"] = 1
        params["colsample_bytree"] = 0.67
        params["silent"] = 1
        params["max_depth"] = self.max_depth
        params["seed"] = self.random_state
        params["nthread"] = N_JOBS
        return list(params.items())

    def _raw(self, matrix: xgb.DMatrix) -> np.ndarray:
        preds = self.booster_.predict(matrix, iteration_range=(0, NUM_ROUNDS - 1))
        return np.clip(preds, -0.99, 8.99)

    def fit(self, X: pd.DataFrame, y: Any) -> "OffsetBooster":
        y = np.asarray(y).astype(int)
        self.classes_ = np.arange(1, NUM_CLASSES + 1)
        xgtrain = xgb.DMatrix(X, y)
        # The scheduler sets the rate after a round, the author's learning_rates before it.
        schedule = xgb.callback.LearningRateScheduler(lambda i: ETA_LIST[min(i + 1, NUM_ROUNDS - 1)])
        self.booster_ = xgb.train(self._params(), xgtrain, NUM_ROUNDS, callbacks=[schedule])
        train_preds = self._raw(xgtrain)
        offsets = np.array(START_OFFSETS)
        data = np.vstack((train_preds, train_preds, y))
        for j in range(NUM_CLASSES):
            data[1, data[0].astype(int) == j] = data[0, data[0].astype(int) == j] + offsets[j]
        for j in range(NUM_CLASSES):
            def train_offset(x: Any, j: int = j) -> float:
                return -apply_offset(data, x, j)
            offsets[j] = np.asarray(fmin_powell(train_offset, offsets[j])).item()
        self.offsets_ = offsets
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        test_preds = self._raw(xgb.DMatrix(X))
        data = np.vstack((test_preds, test_preds))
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
    return Pipeline([("features", AuthorFeatures()), ("model", OffsetBooster())])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    train, held = frame.loc[~test], frame.loc[test]
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    prepare, model = pipeline[:-1], pipeline.steps[-1][1]
    features = prepare.fit_transform(pd.concat([train, held]).drop(columns=[TARGET]))
    model.fit(features.iloc[:len(train)], train[TARGET])
    predicted = model.predict(features.iloc[len(train):])
    metric = cohen_kappa_score(held[TARGET], predicted, weights="quadratic")
    return RunResult(float(metric), held.index.to_numpy(), predicted)
