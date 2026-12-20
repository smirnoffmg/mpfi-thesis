"""CES adapter: Kaggle kernel qwang88/testtest2 (E70, 01.11.2026).

prudential-life-insurance-assessment: the risk class of a life insurance applicant. The
script's single model, an XGBoost regression on the class number, re-expressed as a
scikit-learn Pipeline; the script is not executed. Line numbers are those of
original/testtest2.py.

  prepare — over training and test rows together, as the author appends them (line 46):
            Product_Info_2's first and second characters as new columns (lines 50–51),
            the three as pd.factorize codes in order of appearance (lines 54–56),
            BMI_Age = BMI · Ins_Age (line 58), Med_Keywords_Count = the row sum of the
            Medical_Keyword_ columns (lines 60–61), every gap -1 (line 65); Id,
            Medical_History_10 and Medical_History_24 dropped (lines 35, 75–76).
  model   — xgb.train, objective reg:linear (now reg:squarederror), eta 0.05,
            min_child_weight 240, subsample 0.9, colsample_bytree 0.67, max_depth 6,
            700 rounds (lines 14–26, 36, 79, 83); no seed, so xgboost's default 0, here
            the run's model seed. The author passes learning_rates (0.05 for 200 rounds,
            then 0.02; lines 38–39, 83), but his xgboost (last run 29.01.2016; tag 0.47 of
            14.01.2016, training.py unchanged in train() until 28.02.2016) applied
            learning_rates only in the early-stopping branch, so all 700 rounds ran at
            eta 0.05; so here. Predictions with ntree_limit = best_iteration, which without
            early stopping that xgboost set to nboost − 1, so 699 of the 700 trees
            (line 86); clipped to [−0.99, 8.99] (line 87).
  classes — the author submits the clipped regression output as it is (lines 89–91);
            kappa needs classes, and the script's own rule for scoring a regression
            output is eval_wrapper (lines 7–12): round, clip to the range of the true
            classes (1..8). That is the prediction here and in the E71 output of the
            original.

The script is yangnanhai/testtest (also in the frame) with the per-bin offsets fitted by
fmin_powell removed; fmin_powell, eval_wrapper, apply_offset and num_classes stay in the
script unused (lines 4, 7–12, 28–32, 37). Like the author's concatenation, prepare is fitted on every row at once: the
training part first, the holdout after; the model sees the training part.

Not carried over: the parameter print (line 80) and the submission file (lines 89–91);
the test rows' split by Response (lines 68–72) is the run's holdout. ml_metrics (line 5)
is needed only by eval_wrapper's kappa, which the run takes from scikit-learn.

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
quadratic weighted kappa (the competition's), predictions are the classes.
"""

import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin
from sklearn.metrics import cohen_kappa_score
from sklearn.pipeline import Pipeline

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "qwang88/testtest2"
COMPETITION = "prudential-life-insurance-assessment"
TASK = "ordinal"
TARGET = "Response"
METRIC = "quadratic_kappa"
MSS_COLUMNS = ("BMI", "Wt", "Medical_History_15")  # 20.10/4
# The booster's settings live inside the wrapper; mpfi moves them by name (PPS).
MODEL_PARAMS = ("max_depth", "min_child_weight")
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))
COLUMNS_TO_DROP = ["Id", "Medical_History_10", "Medical_History_24"]
NUM_ROUNDS = 700


class AuthorPrepare(BaseEstimator, TransformerMixin):
    """Lines 46–65 over the rows it is given."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorPrepare":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()
        df['Product_Info_2_char'] = df.Product_Info_2.str[0]
        df['Product_Info_2_num'] = df.Product_Info_2.str[1]
        df['Product_Info_2'] = pd.factorize(df['Product_Info_2'])[0]
        df['Product_Info_2_char'] = pd.factorize(df['Product_Info_2_char'])[0]
        df['Product_Info_2_num'] = pd.factorize(df['Product_Info_2_num'])[0]
        df['BMI_Age'] = df['BMI'] * df['Ins_Age']
        med_keyword_columns = df.columns[df.columns.str.startswith('Medical_Keyword_')]
        df['Med_Keywords_Count'] = df[med_keyword_columns].sum(axis=1)
        df = df.fillna(-1)
        return df.drop(columns=COLUMNS_TO_DROP, errors="ignore")


class AuthorXGB(RegressorMixin, BaseEstimator):
    """Lines 75–87 and eval_wrapper's rounding: the booster, cut into classes 1..8."""

    def __init__(self, eta: float = 0.05, min_child_weight: float = 240, subsample: float = 0.9,
                 colsample_bytree: float = 0.67, max_depth: int = 6,
                 num_rounds: int = NUM_ROUNDS, random_state: int = 0) -> None:
        self.eta = eta
        self.min_child_weight = min_child_weight
        self.subsample = subsample
        self.colsample_bytree = colsample_bytree
        self.max_depth = max_depth
        self.num_rounds = num_rounds
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y: Any) -> "AuthorXGB":
        params = {"objective": "reg:squarederror", "eta": self.eta,
                  "min_child_weight": self.min_child_weight, "subsample": self.subsample,
                  "colsample_bytree": self.colsample_bytree, "max_depth": self.max_depth,
                  "seed": self.random_state, "nthread": N_JOBS}
        self.booster_ = xgb.train(list(params.items()), xgb.DMatrix(X, np.asarray(y)),
                                  self.num_rounds)
        return self

    def predict_raw(self, X: pd.DataFrame) -> np.ndarray:
        limit = self.booster_.num_boosted_rounds() - 1
        preds = self.booster_.predict(xgb.DMatrix(X), iteration_range=(0, limit))
        return np.clip(preds, -0.99, 8.99)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return np.clip(np.round(self.predict_raw(X)), 1, 8).astype(int)


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    return Pipeline([("prepare", AuthorPrepare()), ("model", AuthorXGB())])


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
