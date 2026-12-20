"""CES adapter: Kaggle kernel mtinti/xgb-1110-from-vladimir-iglovikov-and-tilii7 (E70, 03.11.2026).

allstate-claims-severity: the loss of an insurance claim. The kernel's script
re-expressed as a scikit-learn Pipeline; the script itself is not executed. Line
numbers are those of xgb-1110-from-vladimir-iglovikov-and-tilii7.py.

  encode — over the training and test rows together (l. 15–19, 34, 41–46): every cat*
           column coded by pd.factorize(sort=True). Fitted on every row at once, training
           part first; id dropped (l. 51–52). No label reaches the coding: it sees features
           only, as the author does with train and test.
  model  — five unshuffled folds of the training part (KFold, l. 57–68); in each fold
           xgb.train (eta 0.001, max_depth 12, min_child_weight 1, subsample 0.8,
           colsample_bytree 0.5, alpha 1, gamma 1, seed 2016 by the author) with the
           author's fair-loss objective, c = 2 (logregobj, l. 21–27), on log(loss + 200),
           up to 100000 rounds, stopping early after 300 rounds without improvement of the
           author's MAE (evalerror, l. 29–31) on the fold's validation rows (l. 84–94);
           the prediction is the mean over the five folds of exp(model.predict(·)) − 200
           (l. 95, 110). model.predict is called as the author calls it, with no tree
           limit, in today's xgboost exactly as in the E71 run of the original.

Not carried over: the out-of-fold predictions, their CV score and temp_scores.txt
(l. 61–64, 97–106, 117–121) — a report that does not reach the submission; the
submission file (l. 111–115); the printing of the evaluation log (verbose_eval of
xgb.train, its default) — it does not change the model. 'silent' and 'verbose_eval' in
the params are not xgboost parameters today and are left out.

The author's seed 2016 is replaced by the run's model seed. Today's libraries (20.10/7):
sklearn.cross_validation.KFold(n, n_folds) is model_selection.KFold(n_splits) with the
same unshuffled folds; xgb.train takes the evaluation function as custom_metric (feval
was removed); the default tree method is hist.

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
MAE (the competition's), predictions are losses.
"""

import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "mtinti/xgb-1110-from-vladimir-iglovikov-and-tilii7"
COMPETITION = "allstate-claims-severity"
TASK = "regression"
TARGET = "loss"
METRIC = "mae"
MSS_COLUMNS = ("cat80", "cat79", "cat100")  # 20.10/4
# The XGBoost settings live inside the wrapper; mpfi moves them by name (PPS).
MODEL_PARAMS = ("max_depth", "min_child_weight")
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))
SHIFT = 200
N_FOLDS = 5


def logregobj(preds: np.ndarray, dtrain: xgb.DMatrix) -> tuple[np.ndarray, np.ndarray]:
    labels = dtrain.get_label()
    con = 2
    x = preds - labels
    grad = con * x / (np.abs(x) + con)
    hess = con ** 2 / (np.abs(x) + con) ** 2
    return grad, hess


def evalerror(preds: np.ndarray, dtrain: xgb.DMatrix) -> tuple[str, float]:
    labels = dtrain.get_label()
    return 'mae', float(mean_absolute_error(np.exp(preds), np.exp(labels)))


class AuthorEncode(BaseEstimator, TransformerMixin):
    """Lines 34, 41–42 and 51–52 over every row."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorEncode":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        joined = X.reset_index(drop=True).copy()
        for column in [n for n in joined.columns if n.startswith('cat')]:
            joined[column] = pd.factorize(joined[column].values, sort=True)[0]
        return joined.drop(columns=["id"])


class FoldFairXGB(RegressorMixin, BaseEstimator):
    """Lines 57–110: fold-averaged fair-loss xgboost with early stopping on each fold."""

    def __init__(self, random_state: int = 2016, max_depth: int = 12,
                 min_child_weight: int = 1) -> None:
        self.random_state = random_state
        self.max_depth = max_depth
        self.min_child_weight = min_child_weight

    def fit(self, X: pd.DataFrame, y: Any) -> "FoldFairXGB":
        X = X.reset_index(drop=True)
        y = np.log(pd.Series(np.asarray(y)) + SHIFT)
        params = {'min_child_weight': self.min_child_weight, 'eta': 0.001, 'colsample_bytree': 0.5,
                  'max_depth': self.max_depth, 'subsample': 0.8, 'alpha': 1, 'gamma': 1,
                  'seed': self.random_state, 'nthread': N_JOBS}
        self.boosters_ = []
        for train_index, test_index in KFold(n_splits=N_FOLDS).split(X):
            xgtrain = xgb.DMatrix(X.iloc[train_index], label=y.iloc[train_index])
            xgtrain_2 = xgb.DMatrix(X.iloc[test_index], label=y.iloc[test_index])
            watchlist = [(xgtrain, 'train'), (xgtrain_2, 'eval')]
            self.boosters_.append(xgb.train(params, xgtrain, 100000, watchlist, obj=logregobj,
                                            custom_metric=evalerror, early_stopping_rounds=300,
                                            verbose_eval=False))
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        xgtest = xgb.DMatrix(X)
        prediction = np.zeros(len(X))
        for model in self.boosters_:
            prediction += np.exp(model.predict(xgtest)) - SHIFT
        return prediction / N_FOLDS


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    return Pipeline([("encode", AuthorEncode()), ("model", FoldFairXGB())])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    train, held = frame.loc[~test], frame.loc[test]
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    prepare, model = pipeline[:-1], pipeline.steps[-1][1]
    features = prepare.fit_transform(pd.concat([train, held]).drop(columns=[TARGET]))
    model.fit(features.iloc[:len(train)], train[TARGET].to_numpy())
    predicted = model.predict(features.iloc[len(train):])
    return RunResult(float(mean_absolute_error(held[TARGET], predicted)), held.index.to_numpy(), predicted)
