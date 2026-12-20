"""CES adapter: Kaggle kernel nicapotato/lgbm-cv-tuning-and-seed-diversification (E70, 03.11.2026).

santander-value-prediction-challenge: the value of a customer's transactions. The
notebook's pipeline re-expressed as a scikit-learn Pipeline; the notebook is not
executed. Cell numbers are those of lgbm-cv-tuning-and-seed-diversification.ipynb.

  select   — ID as the index and the target dropped (cell 1); every other column of the
             table is a feature, in the table's order (cell 2: vocab = df.columns).
  model    — log1p of the target (cell 1) in one lgb.Dataset (cell 2). LightGBM gbdt
             regression, rmse, 180 leaves, max_depth −1, feature_fraction 0.5,
             bagging_fraction 0.5 every 4 iterations, reg_alpha 0.3, reg_lambda 0.1,
             min_child_weight 10, zero_as_missing (cell 4). Learning-rate tuning by
             lgb.cv, 5 folds without stratification, fold seed 23, stopping after 75
             rounds: lr 0.01 up to 2000 rounds (cell 6), then 0.012 and 0.008 up to 10000
             (cell 9); each gives its round np.argmin of the cv rmse and its score.
             The row with the lowest score gives the number of rounds (cell 12); four
             models of optimal_rounds + 1 rounds with LightGBM seeds 27, 22, 300, 401
             (cell 13), each predicting the holdout; exact zeros become 1e-6, the four
             are averaged and sent back through expm1 (cells 13–14, the submission).

Kept as the author wrote it: the results table holds the same params dict in every
row and cell 9 changes its learning rate in place, so the "best parameters" of cell 12
always carry the last learning rate (0.008), whichever row has the best score; only the
number of rounds comes from the best row. The cv boosters run with LightGBM's default
seeds (the author sets none until cell 13).

Seeds: model seed 0 is the author's run (fold seed 23, final seeds 27, 22, 300, 401,
no LightGBM seed in the cv). Model seed s > 0 adds s to the fold seed and to the four
final seeds and passes LightGBM's master seed s to the cv boosters; the E71 noise run of
the original makes the same changes (patches-noise.json), the same as s = 1.

Behaviour on today's libraries (20.10/7), the same as the E71 check gives the original:
early_stopping_rounds and verbose_eval of lgb.cv are LightGBM 4 callbacks, and the cv
history key is "valid rmse-mean" instead of "rmse-mean".

Not carried over: timing prints, the results-table displays (cells 7, 10), the feature
importance plot and the correlation heatmap of the seed models (cell 13), the
submission file.

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
RMSLE (the competition's), predictions are target values.

Data: the competition's training frame as check-data built it (E65), cached as
<data_dir>/frame.parquet on first load.
"""

import os
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin
from sklearn.pipeline import Pipeline

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "nicapotato/lgbm-cv-tuning-and-seed-diversification"
COMPETITION = "santander-value-prediction-challenge"
TASK = "regression"
TARGET = "target"
METRIC = "rmsle"
MSS_COLUMNS = ("f190486d6", "024c577b9", "5c6487af1")  # 20.10/4
# The boosters are built in fit; mpfi moves their settings by these names (PPS).
MODEL_PARAMS = ("num_leaves", "min_child_weight")
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))
LGBM_PARAMS = {
    "task": "train", "boosting_type": "gbdt", "objective": "regression", "metric": "rmse",
    "learning_rate": 0.01, "feature_fraction": 0.50, "bagging_fraction": 0.50,
    "bagging_freq": 4, "max_depth": -1, "reg_alpha": 0.3, "reg_lambda": 0.1,
    "zero_as_missing": True,
}
# (learning rate, num_boost_round) of the cv runs: cell 6, then the loop of cell 9.
CV_RUNS = ((0.01, 2000), (0.012, 10000), (0.008, 10000))
FOLD_SEED = 23
FINAL_SEEDS = (27, 22, 300, 401)


class AuthorColumns(BaseEstimator, TransformerMixin):
    """Cells 1–2: everything but ID, in the table's order."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorColumns":
        self.columns_ = [c for c in X.columns if c != "ID"]
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return X[self.columns_]


class SeedDiversifiedLightGBM(RegressorMixin, BaseEstimator):
    """Cells 4–14: rounds tuned by lgb.cv, then four seeds averaged after expm1."""

    def __init__(self, num_leaves: int = 180, min_child_weight: float = 10,
                 random_state: int = 0) -> None:
        self.num_leaves = num_leaves
        self.min_child_weight = min_child_weight
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y: Any) -> "SeedDiversifiedLightGBM":
        lgtrain = lgb.Dataset(X, np.log1p(pd.Series(np.asarray(y, dtype=float))),
                              feature_name="auto")
        params: dict[str, Any] = {**LGBM_PARAMS, "num_leaves": self.num_leaves,
                                  "min_child_weight": self.min_child_weight,
                                  "num_threads": N_JOBS, "verbose": -1}
        if self.random_state:
            params["seed"] = self.random_state
        scores, rounds = [], []
        for learning_rate, num_boost_round in CV_RUNS:
            params["learning_rate"] = learning_rate
            history = lgb.cv(params=params, train_set=lgtrain, num_boost_round=num_boost_round,
                             stratified=False, nfold=5, seed=FOLD_SEED + self.random_state,
                             callbacks=[lgb.early_stopping(75, verbose=False)])
            rounds.append(int(np.argmin(history["valid rmse-mean"])))
            scores.append(min(history["valid rmse-mean"]))
        self.cv_scores_ = scores
        self.optimal_rounds_ = rounds[int(np.argmin(scores))]
        self.boosters_ = []
        for seed in FINAL_SEEDS:
            params["seed"] = seed + self.random_state
            self.boosters_.append(lgb.train(params, lgtrain,
                                            num_boost_round=self.optimal_rounds_ + 1))
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        predictions = pd.DataFrame({i: b.predict(X) for i, b in enumerate(self.boosters_)})
        return np.expm1(predictions.replace(0, 0.000001).mean(axis=1)).to_numpy()


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    return Pipeline([("select", AuthorColumns()), ("model", SeedDiversifiedLightGBM())])


def rmsle(y: Any, y0: Any) -> float:
    return float(np.sqrt(np.mean(np.power(np.log1p(y) - np.log1p(y0), 2))))


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    features = frame.drop(columns=[TARGET])
    pipeline.fit(features.loc[~test], frame.loc[~test, TARGET])
    predicted = pipeline.predict(features.loc[test])
    return RunResult(rmsle(frame.loc[test, TARGET], predicted), frame.index[test].to_numpy(), predicted)
