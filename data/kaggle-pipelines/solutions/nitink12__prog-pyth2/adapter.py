"""CES adapter: Kaggle kernel nitink12/prog-pyth2 (E70, 05.11.2026).

allstate-claims-severity: the loss of an insurance claim. The kernel's script
re-expressed as a scikit-learn Pipeline; the script itself is not executed. Line
numbers are those of prog-pyth2.py.

  features — over the training and test rows together (l. 41–85): every 'cat' column
             coded by its place in the sorted list of its values over all rows
             (l. 44–55; the sorts and the reorder by id leave the rows as they were);
             cont15, the mean of cont1–cont14 (l. 60–61); cont16, first their product
             and then overwritten by cont15 ** (1/14) (l. 63–64, kept as written);
             square roots of cont1, 4, 5, 8, 10, 11, 12 and logs of cont6, 7, 9, 13
             (+ 0.1) after min-max scaling over all rows (l. 66–77); cont14 as
             (max(cont14 − 0.179722, 0) / 0.665122) ** 0.25 (l. 78); id dropped (l. 83).
             Fitted on every row at once, training part first, as in `run`.
  model    — the mean over five shuffled folds (random_state 1, the author's SEED) of
             xgboost (reg:linear, eta 0.05, max_depth 10, colsample_bytree 0.3085,
             subsample 0.993, gamma 0.629, min_child_weight 4.2922, 634 rounds, seed the
             run's model seed), each trained on four folds of log(loss); the test
             prediction is exp of the mean of the five fold predictions (l. 92–154).

The script is zfturbo/singel-model-lb-1117 with its fold wrapper from
mmueller/stacking-starter; the encoding, the cont formulas and constants, the xgboost
settings and the 634 rounds (comment "LB 1117.65579") were chosen there on the full
Kaggle data and are typed in by hand (04.11 j, k; 05.11 l).

Not carried over: the out-of-fold predictions and their CV print (l. 122, 151; they feed
nothing into the submission) and the shape and parameter prints (l. 86, 147); the
submission file (l. 155) is replaced by the returned predictions.

Today's libraries (20.10/7), the same as the E71 check gives the original:
sklearn.cross_validation.KFold(n, n_folds, shuffle, random_state) →
sklearn.model_selection.KFold(n_splits, shuffle, random_state).split, the folds of the
same seed. The author's xgboost seed (SEED 1) is the run's model seed here; the fold seed
stays 1.

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
MAE (the competition's), predictions are losses.
"""

import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn import preprocessing
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "nitink12/prog-pyth2"
COMPETITION = "allstate-claims-severity"
TASK = "regression"
TARGET = "loss"
METRIC = "mae"
MSS_COLUMNS = ("cat80", "cat79", "cat100")  # 20.10/4
# The XGBoost settings live inside the wrapper; mpfi moves them by name (PPS).
MODEL_PARAMS = ("max_depth", "min_child_weight")
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))
ID = "id"
NFOLDS = 5
FOLD_SEED = 1
NROUNDS = 634


class AuthorFeatures(BaseEstimator, TransformerMixin):
    """Lines 41–85 over every row given."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorFeatures":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        train_test = X.reset_index(drop=True).copy()
        train_test[ID] = pd.Categorical(train_test[ID], train_test[ID].values.tolist())
        cats = [feat for feat in X.columns if 'cat' in feat]
        for cat in cats:
            sorting_list = np.unique(sorted(train_test[cat], key=lambda x: (str.lower(x), x)))
            train_test[cat] = pd.Categorical(train_test[cat], sorting_list)
            train_test = train_test.sort_values(cat)
            train_test[cat] = pd.factorize(train_test[cat], sort=True)[0]
        train_test = train_test.sort_values(ID)

        conts = [f"cont{i}" for i in range(1, 15)]
        # Left to right, as the author's chain of + and *: float sums depend on the order.
        total = train_test["cont1"]
        for c in conts[1:]:
            total = total + train_test[c]
        train_test["cont15"] = total / 14
        product = train_test["cont1"]
        for c in conts[1:]:
            product = product * train_test[c]
        train_test["cont16"] = product
        train_test["cont16"] = train_test["cont15"] ** (1 / 14)
        for c in ("cont1", "cont4", "cont5", "cont8", "cont10", "cont11", "cont12"):
            train_test[c] = np.sqrt(preprocessing.minmax_scale(train_test[c]))
        for c in ("cont6", "cont7", "cont9", "cont13"):
            train_test[c] = np.log(preprocessing.minmax_scale(train_test[c]) + 0000.1)
        train_test["cont14"] = (np.maximum(train_test["cont14"] - 0.179722, 0) / 0.665122) ** 0.25
        return train_test.drop(columns=[ID])


class FoldAverageXgb(RegressorMixin, BaseEstimator):
    """Lines 92–154: five fold models on log(loss), the test prediction exp of their mean."""

    def __init__(self, random_state: int = 0, max_depth: int = 10,
                 min_child_weight: float = 4.2922) -> None:
        self.random_state = random_state
        self.max_depth = max_depth
        self.min_child_weight = min_child_weight

    def fit(self, X: Any, y: Any) -> "FoldAverageXgb":
        x_train = np.array(X)
        y_train = np.log(np.asarray(y)).ravel()
        params = {'seed': self.random_state, 'colsample_bytree': 0.3085, 'subsample': 0.9930,
                  'eta': 0.05, 'gamma': 0.6290, 'booster': 'gbtree', 'objective': 'reg:linear',
                  'max_depth': self.max_depth, 'min_child_weight': self.min_child_weight,
                  'eval_metric': 'mae', 'nthread': N_JOBS}
        kf = KFold(n_splits=NFOLDS, shuffle=True, random_state=FOLD_SEED)
        self.models_ = []
        for train_index, _ in kf.split(x_train):
            dtrain = xgb.DMatrix(x_train[train_index], label=y_train[train_index])
            self.models_.append(xgb.train(params, dtrain, NROUNDS))
        return self

    def predict(self, X: Any) -> np.ndarray:
        x_test = np.array(X)
        fold_preds = np.empty((NFOLDS, len(x_test)))
        for i, model in enumerate(self.models_):
            fold_preds[i, :] = model.predict(xgb.DMatrix(x_test))
        return np.exp(fold_preds.mean(axis=0))


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    return Pipeline([("features", AuthorFeatures()), ("model", FoldAverageXgb())])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    train, held = frame.loc[~test], frame.loc[test]
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    prepare, model = pipeline[:-1], pipeline.steps[-1][1]
    features = prepare.fit_transform(pd.concat([train, held]).drop(columns=[TARGET]))
    model.fit(features.iloc[:len(train)], train[TARGET].to_numpy())
    predicted = model.predict(features.iloc[len(train):])
    metric = float(mean_absolute_error(held[TARGET], predicted))
    return RunResult(metric, held.index.to_numpy(), predicted)
