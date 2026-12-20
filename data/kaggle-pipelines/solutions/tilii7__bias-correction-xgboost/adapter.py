"""CES adapter: Kaggle kernel tilii7/bias-correction-xgboost (E70, 01.11.2026).

allstate-claims-severity: the loss of an insurance claim. The kernel's script
re-expressed as a scikit-learn Pipeline; the script itself is not executed. Line
numbers are those of bias-correction-xgboost.py.

  features — load_data over the training and test rows together without id and loss
             (l. 34–41): numeric columns whose skew on the training rows exceeds 0.25
             shifted by one and Box-Cox transformed with one lambda for all rows
             (l. 41–52); every cat* column coded by pd.factorize(sort=True) over all
             rows (l. 53–57); all columns standardised by a StandardScaler fitted on
             all rows (l. 22–27, 58–61). Fitted on every row at once, training part
             first (`first_part` rows), as `run` passes them.
  model    — xgb.train on the whole training part for int(376 · (1 + 1/5)) = 451
             rounds (l. 163–172) with the author's params (gbtree, squared error,
             eta 0.1, gamma 0.529, min_child_weight 4.2922, colsample_bytree 0.3085,
             subsample 0.993, max_depth 7, max_delta_step 0; l. 98–110) on log(loss)
             (l. 63), predicting exp(·) (l. 172).

The script writes three submissions and names none of them chosen; by 21.10/1 the last
one is carried over, submission_full-CV-xgb (l. 202–205, clf_fixed). Not carried over:
the five-fold loop with early stopping and its averaged submission (l. 84–145), the
full-data model at the folds' mean round count (l. 151–161) — the first two
submissions; their rounds do not reach clf_fixed, whose 451 rounds are a constant —
the timer, the printouts and the submission files.

The author's params set random_state 1001 (l. 110); here the run's model seed. Today's
xgboost (20.10/7): random_state is an alias of the booster's seed, reg:linear is
squared error, silent is ignored. The author's numeric columns are the non-object ones
(l. 40); pandas 3 reads strings as str, so here the numeric dtypes are taken, which are
the same cont* columns.

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
MAE (the competition's), predictions are losses.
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
from sklearn.preprocessing import StandardScaler

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "tilii7/bias-correction-xgboost"
COMPETITION = "allstate-claims-severity"
TASK = "regression"
TARGET = "loss"
METRIC = "mae"
MSS_COLUMNS = ("cat80", "cat79", "cat100")  # 20.10/4
# The XGBoost settings live inside the wrapper; mpfi moves them by name (PPS).
MODEL_PARAMS = ("max_depth", "min_child_weight")
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))
FOLDS = 5
N_FIXED = 376


class AuthorFeatures(BaseEstimator, TransformerMixin):
    """Lines 34–61 over every row; skew is judged on the first `first_part` rows."""

    def __init__(self, first_part: int = 0) -> None:
        self.first_part = first_part

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorFeatures":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        train_test = X.drop(columns=["id"]).reset_index(drop=True).copy()
        cut = self.first_part or len(train_test)
        numeric_feats = [c for c in train_test.columns if pd.api.types.is_numeric_dtype(train_test[c])]
        skewed = train_test.iloc[:cut][numeric_feats].apply(lambda x: skew(x.dropna()))
        for feats in skewed[skewed > 0.25].index:
            train_test[feats] = train_test[feats] + 1
            train_test[feats], _ = boxcox(train_test[feats])
        for feat in [f for f in train_test.columns if 'cat' in f]:
            train_test[feat] = pd.factorize(train_test[feat], sort=True)[0]
        scaled = StandardScaler().fit(train_test).transform(train_test)
        return pd.DataFrame(scaled, columns=train_test.columns)


class FixedRoundsXGB(RegressorMixin, BaseEstimator):
    """Lines 98–110 and 163–172: one booster on log(loss) for a fixed number of rounds."""

    def __init__(self, num_rounds: int = int(N_FIXED * (1 + (1. / FOLDS))), random_state: int = 0,
                 max_depth: int = 7, min_child_weight: float = 4.2922) -> None:
        self.num_rounds = num_rounds
        self.random_state = random_state
        self.max_depth = max_depth
        self.min_child_weight = min_child_weight

    def fit(self, X: pd.DataFrame, y: Any) -> "FixedRoundsXGB":
        params = {'booster': 'gbtree', 'objective': "reg:linear", 'eval_metric': 'mae', 'eta': 0.1,
                  'gamma': 0.5290, 'min_child_weight': self.min_child_weight, 'colsample_bytree': 0.3085,
                  'subsample': 0.9930, 'max_depth': self.max_depth, 'max_delta_step': 0,
                  'random_state': self.random_state, 'nthread': N_JOBS}
        d_train_full = xgb.DMatrix(np.asarray(X), label=np.log(np.asarray(y)))
        self.booster_ = xgb.train(params, d_train_full, self.num_rounds,
                                  [(d_train_full, 'train')], verbose_eval=False)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return np.exp(self.booster_.predict(xgb.DMatrix(np.asarray(X))))


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    return Pipeline([("features", AuthorFeatures()), ("model", FixedRoundsXGB())])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    train, held = frame.loc[~test], frame.loc[test]
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    if "features" in pipeline.named_steps:
        pipeline.set_params(features__first_part=len(train))
    prepare, model = pipeline[:-1], pipeline.steps[-1][1]
    features = prepare.fit_transform(pd.concat([train, held]).drop(columns=[TARGET]))
    model.fit(features.iloc[:len(train)], train[TARGET].to_numpy())
    predicted = model.predict(features.iloc[len(train):])
    return RunResult(float(mean_absolute_error(held[TARGET], predicted)), held.index.to_numpy(), predicted)
