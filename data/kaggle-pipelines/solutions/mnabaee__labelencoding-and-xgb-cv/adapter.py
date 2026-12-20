"""CES adapter: Kaggle kernel mnabaee/labelencoding-and-xgb-cv (E70, 01.11.2026).

allstate-claims-severity: the loss of an insurance claim. The notebook's pipeline
re-expressed as a scikit-learn Pipeline; the notebook is not executed. Cell numbers are
those of labelencoding-and-xgb-cv.ipynb.

  features — over the training and test rows together, training part first (the
             author judges nothing on one part alone, so no `first_part` is needed): the
             id column dropped and the frame taken as a matrix (cell 3); one
             LabelEncoder fitted on the values of all 116 categorical columns of both
             parts at once, so a letter code means the same in every column, and each
             column coded with it (cells 5–6); everything cast to float (cell 7); every
             numeric column whose skew over training and test rows together exceeds
             0.25 in absolute value shifted by one and Box-Cox transformed with one
             lambda for all rows (cell 8; the skew test runs over the coded categorical
             columns too, but only columns from index 116 on are transformed).
  model    — xgboost on the raw loss (reg:linear, max_depth 7, min_child_weight 4.2922,
             gamma 0.529, colsample_bytree 0.3085, subsample 0.993 — the dict literal
             names subsample twice and Python keeps the second —, both learning_rate 0.01
             and eta 0.1, which are one parameter in xgboost: the booster's saved
             config shows eta 0.01 in xgboost 3.4.1; seed 0): xgb.cv with 4 unstratified folds (seed 0)
             and up to 2001 rounds, stopping when the test MAE has not improved for 25
             rounds; then one model trained on every training row for the number of
             rounds of the CV history minus one (cell 9), which predicts the test rows
             (cell 10). On the shared training part the CV never stops early: 2001
             rounds of history, 2000 rounds trained. The unused keys of the dict (silent, nrounds) are passed as the
             author passes them.

Not transferred: the printed sklearn version and shapes (cells 1–2, 5, 7), the target
histogram (cell 4), the plot of the CV curves (cell 9) and the submission file (cell 11);
none of them reaches the predictions.

Today's libraries (20.10/7), the same as the E71 check gives the original: pandas
`to_numpy()` for the removed `as_matrix()`, `float` for the removed `np.float`.

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric MAE
(the competition's), predictions are losses.
"""

import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.stats import boxcox, skew
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin
from sklearn.metrics import mean_absolute_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "mnabaee/labelencoding-and-xgb-cv"
COMPETITION = "allstate-claims-severity"
TASK = "regression"
TARGET = "loss"
METRIC = "mae"
MSS_COLUMNS = ("cat80", "cat79", "cat100")  # 20.10/4
# The XGBoost settings live inside the wrapper; mpfi moves them by name (PPS).
MODEL_PARAMS = ("max_depth", "min_child_weight")
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))
N_CATEGORICAL = 116


class AuthorFeatures(BaseEstimator, TransformerMixin):
    """Cells 3 and 5–8 over every row: one label coding for all categories, Box-Cox of skewed columns."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorFeatures":
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        samples = X.to_numpy()[:, 1:]
        le = LabelEncoder()
        le.fit(np.asarray(list(samples[:, 0:N_CATEGORICAL].flat)))
        for col in range(N_CATEGORICAL):
            samples[:, col] = le.transform(samples[:, col])
        samples = samples.astype(float)
        for idx in range(samples.shape[1]):
            skew_ = skew(samples[:, idx])
            if abs(skew_) > 0.25 and idx >= N_CATEGORICAL:
                samples[:, idx], _ = boxcox(samples[:, idx] + 1)
        return samples


class CVRoundsXGB(RegressorMixin, BaseEstimator):
    """Cell 9: rounds chosen by 4-fold xgb.cv with early stopping, then one model on all rows."""

    def __init__(self, random_state: int = 0, max_depth: int = 7,
                 min_child_weight: float = 4.2922) -> None:
        self.random_state = random_state
        self.max_depth = max_depth
        self.min_child_weight = min_child_weight

    def _params(self) -> dict[str, Any]:
        return {
            'seed': self.random_state,
            'colsample_bytree': 0.3085,
            'silent': 1,
            'subsample': 0.9930,
            'learning_rate': 0.01,
            'objective': 'reg:linear',
            'max_depth': self.max_depth,
            'num_parallel_tree': 1,
            'min_child_weight': self.min_child_weight,
            'eval_metric': 'mae',
            'eta': 0.1,
            'gamma': 0.5290,
            'max_delta_step': 0,
            'booster': 'gbtree',
            'nrounds': 1001,
            'nthread': N_JOBS,
        }

    def fit(self, X: np.ndarray, y: Any) -> "CVRoundsXGB":
        params = self._params()
        dtrain = xgb.DMatrix(X, label=np.asarray(y, dtype=float))
        cv_res = xgb.cv(params, dtrain, num_boost_round=2001, nfold=4, seed=self.random_state,
                        stratified=False, early_stopping_rounds=25, verbose_eval=False)
        self.n_rounds_ = cv_res.shape[0] - 1
        self.booster_ = xgb.train(params, dtrain, self.n_rounds_)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.booster_.predict(xgb.DMatrix(X))


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    return Pipeline([("features", AuthorFeatures()), ("model", CVRoundsXGB())])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    train, held = frame.loc[~test], frame.loc[test]
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    prepare, model = pipeline[:-1], pipeline.steps[-1][1]
    features = prepare.fit_transform(pd.concat([train, held]).drop(columns=[TARGET]))
    model.fit(features[:len(train)], train[TARGET].to_numpy())
    predicted = model.predict(features[len(train):])
    return RunResult(float(mean_absolute_error(held[TARGET], predicted)), held.index.to_numpy(), predicted)
