"""CES adapter: Kaggle kernel janekk/xgboost-with-optimized-offsets (E70, 05.11.2026).

prudential-life-insurance-assessment: the risk class (1–8) of a life insurance
applicant. The author's script re-expressed as a scikit-learn Pipeline; the script is not
executed. Line numbers are those of original/xgboost-with-optimized-offsets.py.

  frame   — the author's preparation of train and test appended together (lines 43–57),
            fitted on every row at once like the author's `all_data`: the training part
            first, the holdout after. Product_Info_2 as pd.factorize codes in order of
            first appearance over both parts (line 47), every gap filled with -1 (line 51),
            and a column `Split` of random integers 0–4 drawn from numpy's global
            generator over all rows (line 57) — the author never drops it, so it is a
            feature of the model; here it is drawn from RandomState(model seed) (01.11 a).
            Id dropped (lines 35, 64).
  model   — xgb.train with the author's parameter list (reg:linear, eta 0.1,
            min_child_weight 80, subsample 0.75, colsample_bytree 0.30, silent 1,
            max_depth 9; lines 14–26) for 250 rounds (lines 36, 72); xgboost's default
            seed (0) replaced by the run seed. Predictions on the training rows and the
            holdout clipped to [-0.99, 8.99] (lines 78–79); eight offsets, starting at
            -0.5, fitted one after another by fmin_powell on the training predictions
            to maximise the quadratic weighted kappa of ml_metrics (lines 7–12, 28–32,
            81–86), each added to the predictions whose integer part is its class
            (lines 88–91); the result clipped to [1, 8], rounded and cast to int (line 93).

Not carried over: the print of the parameters and of the training score (lines 69, 76;
the score is computed on the training predictions and feeds nothing), the submission file
(lines 95–97).

Behaviour on today's libraries (20.10/7), the same as the E71 check gives the original:
`model.predict(..., ntree_limit=model.best_iteration)` (lines 75, 77) predicts with every
one of the 250 trees, since xgboost 3 has neither `ntree_limit` nor a `best_iteration`
without early stopping; ml_metrics 0.1.4 does not build under Python 3.12 (`use_2to3`), so
its quadratic_weighted_kappa module is copied below unchanged; `DataFrame.append` is
`pd.concat`; fmin_powell returns a one-element array, which NumPy 2 no longer writes into
a scalar slot, so its `.item()` is taken (line 86).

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

NAME = "janekk/xgboost-with-optimized-offsets"
COMPETITION = "prudential-life-insurance-assessment"
TASK = "ordinal"
TARGET = "Response"
METRIC = "quadratic_kappa"
MSS_COLUMNS = ("BMI", "Wt", "Medical_History_15")  # 20.10/4
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))
NUM_CLASSES = 8


# ml_metrics 0.1.4, ml_metrics/quadratic_weighted_kappa.py, the three functions the
# author's quadratic_weighted_kappa uses, unchanged (the package does not build today).
def confusion_matrix(rater_a, rater_b, min_rating=None, max_rating=None):  # type: ignore[no-untyped-def]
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


def histogram(ratings, min_rating=None, max_rating=None):  # type: ignore[no-untyped-def]
    if min_rating is None:
        min_rating = min(ratings)
    if max_rating is None:
        max_rating = max(ratings)
    num_ratings = int(max_rating - min_rating + 1)
    hist_ratings = [0 for x in range(num_ratings)]
    for r in ratings:
        hist_ratings[r - min_rating] += 1
    return hist_ratings


def quadratic_weighted_kappa(rater_a, rater_b, min_rating=None, max_rating=None):  # type: ignore[no-untyped-def]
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
    y = np.array(y)
    y = y.astype(int)
    yhat = np.array(yhat)
    yhat = np.clip(np.round(yhat), np.min(y), np.max(y)).astype(int)
    return quadratic_weighted_kappa(yhat, y)


def apply_offset(data: np.ndarray, bin_offset: Any, sv: int, scorer: Any = eval_wrapper) -> float:
    # data has the format of pred=0, offset_pred=1, labels=2 in the first dim
    data[1, data[0].astype(int) == sv] = data[0, data[0].astype(int) == sv] + bin_offset
    score = scorer(data[1], data[2])
    return score


class AuthorFrame(BaseEstimator, TransformerMixin):
    """Lines 43–57 over every row given; `Split` from the run's seed (01.11 a)."""

    def __init__(self, random_state: int = 0) -> None:
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorFrame":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        all_data = X.copy()
        all_data['Product_Info_2'] = pd.factorize(all_data['Product_Info_2'])[0]
        all_data = all_data.fillna(-1)
        rng = np.random.RandomState(self.random_state)
        all_data['Split'] = rng.randint(5, size=all_data.shape[0])
        return all_data.drop(columns=['Id'])


class OffsetXGB(RegressorMixin, BaseEstimator):
    """Lines 14–26 and 67–93: the booster and the eight class offsets."""

    def __init__(self, num_rounds: int = 250, random_state: int = 0, max_depth: int = 9,
                 min_child_weight: float = 80) -> None:
        self.num_rounds = num_rounds
        self.random_state = random_state
        self.max_depth = max_depth
        self.min_child_weight = min_child_weight

    def _params(self) -> list[tuple[str, Any]]:
        params: dict[str, Any] = {}
        params["objective"] = "reg:linear"
        params["eta"] = 0.1
        params["min_child_weight"] = self.min_child_weight
        params["subsample"] = 0.75
        params["colsample_bytree"] = 0.30
        params["silent"] = 1
        params["max_depth"] = self.max_depth
        params["nthread"] = N_JOBS
        params["seed"] = self.random_state
        return list(params.items())

    def fit(self, X: pd.DataFrame, y: Any) -> "OffsetXGB":
        y = np.asarray(y)
        xgtrain = xgb.DMatrix(X, y)
        self.booster_ = xgb.train(self._params(), xgtrain, self.num_rounds)
        train_preds = np.clip(self.booster_.predict(xgtrain), -0.99, 8.99)
        offsets = np.ones(NUM_CLASSES) * -0.5
        offset_train_preds = np.vstack((train_preds, train_preds, y))
        for j in range(NUM_CLASSES):
            train_offset = lambda x: -apply_offset(offset_train_preds, x, j)  # noqa: E731
            offsets[j] = fmin_powell(train_offset, offsets[j]).item()
        self.offsets_ = offsets
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        test_preds = np.clip(self.booster_.predict(xgb.DMatrix(X)), -0.99, 8.99)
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
    return Pipeline([("frame", AuthorFrame()), ("model", OffsetXGB())])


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
