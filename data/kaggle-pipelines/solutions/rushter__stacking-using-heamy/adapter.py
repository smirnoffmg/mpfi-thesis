"""CES adapter: Kaggle kernel rushter/stacking-using-heamy (E70, 03.11.2026).

allstate-claims-severity: the loss of an insurance claim. The kernel's heamy stack
re-expressed as a scikit-learn Pipeline; the script itself is not executed. Line numbers
are those of stacking-using-heamy.py.

  encode — training and test rows together without id and loss (l. 32–40); every
           column with "cat" in its name coded by pd.factorize(sort=True) over all those
           rows (l. 43–46), the frame turned into a float matrix (l. 47–48). Fitted on
           every row at once, training part first, as in `run`.
  model  — heamy's ModelsPipeline.stack(k=4, seed=111, full_test=True) (l. 88–98) is
           sklearn's StackingRegressor: out-of-fold predictions over KFold(4, shuffle,
           random_state 111) are the second layer's features, in the order of the
           first-layer models, and every first-layer model is refitted on all training
           rows for the test rows. First layer (l. 55–94):
             xgb  — xgboost, reg:linear (now reg:squarederror), lr 0.01, depth 8,
                    subsample 0.8, colsample_bytree 0.7, min_child_weight 1, 350 rounds,
                    seed 1111 (xgb_first; `num_estimators` is the author's round count);
             et   — ExtraTreesRegressor(100 trees, max_features 0.5, depth 18,
                    min_samples_leaf 4);
             rf   — RandomForestRegressor(125 trees, max_features 0.2, depth 25,
                    min_samples_leaf 4);
             lr   — LinearRegression.
           Second layer (l. 107–115): pipe2.weight([0.75, 0.25]).execute() — each model
           fitted on all stacked training rows, predictions averaged with weights 0.75
           and 0.25 — is sklearn's VotingRegressor with those weights over
             xgb  — xgboost, reg:linear, lr 0.005, depth 10, subsample 0.85,
                    colsample_bytree 0.6, gamma 0.005, 550 rounds, seed 3333 (xgb_stack);
             et   — ExtraTreesRegressor(100 trees, depth 15, max_features 3).
           Trained on the raw loss, predicting losses.

Seeds: the author fixes xgboost's (1111, 3333) and the folds' (111) and leaves both
ExtraTrees and the forest unseeded; by the user's decision of 01.11 (a) the unseeded
ones take the run's model seed and the fixed ones are offset by it, so model seed 0 is
the author's seeds with the forests at 0 (the original's author run in E71 is seeded
the same way, original-env/patches.md).

Two runs with the same seeds give identical predictions at CES_N_JOBS=1 (the default);
with more threads the forests sum their trees' predictions in thread order, and the
last bits of the losses move (MAE equal to all printed digits).

Today's xgboost (20.10/7): `reg:linear` is reg:squarederror, `silent` is gone, the
unknown `num_estimators` key only sets the number of rounds; trees are hist by default.

Not carried over: the commented-out single-stacker variant and validations (l. 100–105,
113), logging, the submission file (l. 117–119).

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
MAE (the competition's), predictions are losses.
"""

import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import (
    ExtraTreesRegressor,
    RandomForestRegressor,
    StackingRegressor,
    VotingRegressor,
)
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "rushter/stacking-using-heamy"
COMPETITION = "allstate-claims-severity"
TASK = "regression"
TARGET = "loss"
METRIC = "mae"
MSS_COLUMNS = ("cat80", "cat79", "cat100")  # 20.10/4
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))
FOLDS, FOLD_SEED = 4, 111
# The author's fixed seeds; the run's model seed is added to them.
AUTHOR_SEEDS = {
    "model__xgb__random_state": 1111,
    "model__final_estimator__xgb__random_state": 3333,
}


class AuthorEncode(BaseEstimator, TransformerMixin):
    """Lines 32–48 over every row given."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorEncode":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.drop(columns=["id"]).reset_index(drop=True)
        for feat in [c for c in df.columns if "cat" in c]:
            df[feat] = pd.factorize(df[feat], sort=True)[0]
        return df.astype(np.float64)


def _first_xgb() -> XGBRegressor:
    return XGBRegressor(objective="reg:squarederror", colsample_bytree=0.7, subsample=0.8,
                        learning_rate=0.01, max_depth=8, n_estimators=350, min_child_weight=1,
                        random_state=1111, n_jobs=N_JOBS)


def _stack_xgb() -> XGBRegressor:
    return XGBRegressor(objective="reg:squarederror", colsample_bytree=0.6, subsample=0.85,
                        learning_rate=0.005, max_depth=10, n_estimators=550, gamma=0.005,
                        random_state=3333, n_jobs=N_JOBS)


def build_pipeline() -> Pipeline:
    first = [
        ("xgb", _first_xgb()),
        ("et", ExtraTreesRegressor(n_estimators=100, max_features=0.5, max_depth=18,
                                   min_samples_leaf=4, n_jobs=N_JOBS)),
        ("rf", RandomForestRegressor(n_estimators=125, max_features=0.2, max_depth=25,
                                     min_samples_leaf=4, n_jobs=N_JOBS)),
        ("lr", LinearRegression()),
    ]
    second = VotingRegressor(
        [("xgb", _stack_xgb()),
         ("et", ExtraTreesRegressor(n_estimators=100, max_depth=15, max_features=3, n_jobs=N_JOBS))],
        weights=[0.75, 0.25],
    )
    model = StackingRegressor(first, final_estimator=second,
                              cv=KFold(FOLDS, shuffle=True, random_state=FOLD_SEED))
    return Pipeline([("encode", AuthorEncode()), ("model", model)])


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    train, held = frame.loc[~test], frame.loc[test]
    params = pipeline.get_params()
    seeded = {k: AUTHOR_SEEDS.get(k, 0) + model_seed for k in params if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    if isinstance(params.get("model__cv"), KFold):
        pipeline.set_params(model__cv=KFold(FOLDS, shuffle=True, random_state=FOLD_SEED + model_seed))
    prepare, model = pipeline[:-1], pipeline.steps[-1][1]
    features = prepare.fit_transform(pd.concat([train, held]).drop(columns=[TARGET]))
    model.fit(features.iloc[:len(train)].to_numpy(), train[TARGET].to_numpy())
    predicted = model.predict(features.iloc[len(train):].to_numpy())
    return RunResult(float(mean_absolute_error(held[TARGET], predicted)), held.index.to_numpy(), predicted)
