"""CES adapter: Kaggle kernel aliajouz/singel-model-lb-1117 (E70, 04.11.2026).

allstate-claims-severity: the loss of an insurance claim. The kernel's script
re-expressed as a scikit-learn Pipeline; the script itself is not executed. Line
numbers are those of singel-model-lb-1117.py.

  features — over the training and test rows together (l. 43): each of cont1–cont14
             min-max scaled over all those rows and put through the author's own power,
             root, exp or log (l. 50–63; cont13 becomes log 0 = -inf at its minimum, see
             below); every categorical column coded by its rank in the list of its values
             present in those rows, sorted by length and then alphabetically (l. 66–89);
             rows back in their order (l. 47, 92); id and loss dropped (l. 99). Fitted on
             every row at once, training part first, as in `run`.
  model    — the mean, in log space, of five xgboost boosters, one per fold of a shuffled
             5-fold split of the training rows with the author's fold seed 1 (l. 107,
             129–145), each trained 362 rounds on log(loss + 200) (l. 40) with eta 0.1,
             depth 7, min_child_weight 4.2922, gamma 0.529, subsample 0.993,
             colsample_bytree 0.3085 (l. 148–166); the prediction is exp(·) − 200
             (l. 169).

Not carried over: the printed shapes and parameters (l. 102, 164), the out-of-fold CV
MAE (l. 168, the oof predictions of the training rows serve only it), the submission
file (l. 171). The author's feval (l. 110–113, 123) has no evaluation set to score and
never runs.

The author's xgboost seed (SEED = 1, l. 25, 166) is the run's model seed here; the fold
seed stays 1, as the author fixed it. Today's xgboost and scikit-learn (20.10/7), as in
the E71 check: sklearn.model_selection.KFold(n_splits, shuffle, random_state).split for
the removed cross_validation.KFold; xgboost refuses inf in its input since 2021 (PR
#6742), so the -inf of cont13 (125 of 100000 rows, 28 in the holdout) is replaced by the
least float32, which keeps it below every other value — a repair chosen here (REVIEW in
check.json); the author's 2016 xgboost took -inf as a value (unverified).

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

NAME = "aliajouz/singel-model-lb-1117"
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
SHIFT = 200
NFOLDS = 5
FOLD_SEED = 1
NROUNDS = 362


def custom_sorting(mylist: list[Any]) -> list[Any]:
    mylist_len = []
    for i in mylist:
        mylist_len.append(len(str(i)))

    all_list: list[Any] = []
    for i in np.unique(sorted(mylist_len)):
        i_list = []
        for j in mylist:
            if len(j) == i:
                i_list.append(j)
        all_list = all_list + i_list
    return all_list


class AuthorFeatures(BaseEstimator, TransformerMixin):
    """Lines 43–99 over every row given."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorFeatures":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        train_test = X.reset_index(drop=True).copy()
        train_test[ID] = pd.Categorical(train_test[ID], train_test[ID].values.tolist())
        mm = preprocessing.minmax_scale
        train_test["cont1"] = (mm(train_test["cont1"])) ** (1 / 4)
        train_test["cont2"] = (mm(train_test["cont2"])) ** (1 / 4)
        train_test["cont3"] = (mm(train_test["cont3"])) ** (4)
        train_test["cont4"] = np.sqrt(mm(train_test["cont4"]))
        train_test["cont5"] = (mm(train_test["cont5"])) ** 2
        train_test["cont6"] = np.exp(mm(train_test["cont6"]))
        train_test["cont7"] = (mm(train_test["cont7"])) ** 4
        train_test["cont8"] = (mm(train_test["cont8"])) ** (1 / 4)
        train_test["cont9"] = (mm(train_test["cont9"])) ** 4
        train_test["cont10"] = np.log1p(mm(train_test["cont10"]))
        train_test["cont11"] = (mm(train_test["cont11"])) ** 4
        train_test["cont12"] = (mm(train_test["cont12"])) ** 4
        with np.errstate(divide="ignore"):
            train_test["cont13"] = np.log(mm(train_test["cont13"]))
        # xgboost 1.4+ refuses inf; the minimum stays below every other value (patches.md).
        train_test["cont13"] = train_test["cont13"].replace(-np.inf, np.finfo(np.float32).min)
        train_test["cont14"] = (mm(train_test["cont14"])) ** 4

        cats = [feat for feat in X.columns if 'cat' in feat]
        for cat in cats:
            mylist = (np.unique(train_test[cat])).tolist()
            sorting_list = custom_sorting(mylist)
            train_test[cat] = pd.Categorical(train_test[cat], sorting_list)
            train_test = train_test.sort_values(cat)
            train_test[cat] = pd.factorize(train_test[cat], sort=True)[0]
        train_test = train_test.sort_values(ID)
        return train_test.drop(columns=[ID])


class FoldAverageXgb(RegressorMixin, BaseEstimator):
    """Lines 107–169: five fold boosters on log(loss + 200), test predictions averaged."""

    def __init__(self, random_state: int = 1, max_depth: int = 7,
                 min_child_weight: float = 4.2922) -> None:
        self.random_state = random_state
        self.max_depth = max_depth
        self.min_child_weight = min_child_weight

    def fit(self, X: pd.DataFrame, y: Any) -> "FoldAverageXgb":
        x_train = np.array(X)
        y_train = np.log(np.asarray(y) + SHIFT).ravel()
        params = {'seed': self.random_state, 'colsample_bytree': 0.3085, 'subsample': 0.9930,
                  'eta': 0.1, 'gamma': 0.5290, 'booster': 'gbtree', 'max_depth': self.max_depth,
                  'min_child_weight': self.min_child_weight, 'eval_metric': 'mae',
                  'nthread': N_JOBS}
        kf = KFold(n_splits=NFOLDS, shuffle=True, random_state=FOLD_SEED)
        self.models_ = []
        for train_index, _ in kf.split(x_train):
            dtrain = xgb.DMatrix(x_train[train_index], label=y_train[train_index])
            self.models_.append(xgb.train(params, dtrain, NROUNDS))
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        dtest = xgb.DMatrix(np.array(X))
        oof_test = np.mean([m.predict(dtest) for m in self.models_], axis=0)
        return np.exp(oof_test) - SHIFT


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
    return RunResult(float(mean_absolute_error(held[TARGET], predicted)), held.index.to_numpy(), predicted)
