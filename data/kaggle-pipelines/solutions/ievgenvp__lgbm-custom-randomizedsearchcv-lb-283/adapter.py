"""CES adapter: Kaggle kernel ievgenvp/lgbm-custom-randomizedsearchcv-lb-283 (E70, 05.11.2026).

porto-seguro-safe-driver-prediction: whether a driver files a claim next year. The
script's LightGBM blend re-expressed as a scikit-learn Pipeline; the script is not
executed. Line numbers are those of lgbm-custom-randomizedsearchcv-lb-283.py.

  features — lines 30–100, kept as written: -1 replaced by NaN (lines 33–38), then -1
             put back in `minus_one` and 0 in `zero_list` (lines 45–60), id dropped,
             the 13 columns of `cat_f` one-hot encoded (pd.get_dummies, each dummy block
             merged at the end in the order of `cat_f`, lines 82–89). Like the author's
             train/test concatenation (line 84), the encoding sees every row at once:
             the training part first, the holdout after (`first_part` rows).
  model    — the author's own random search (lines 117–207): 7 parameter sets drawn
             with Python's `random.choice` from the grid of lines 140–152, each scored by
             mean normalized Gini of a 5-fold StratifiedKFold without shuffling (lines
             129–191) with lgb.train, 10 rounds, early stopping after 5 on the fold's AUC;
             the 5 best sets by mean Gini (line 200, pandas sort as written) are refitted
             on all training rows for 10 rounds and their predictions blended with weights
             0.4, 0.4, 0.1, 0.05, 0.05 (lines 210–242). The search runs inside `fit`.

Seeds: the author seeds numpy (line 25), which nothing in the script draws from;
Python's `random` is unseeded, so the draws of the search are seeded with the run's
model seed (01.11 a); LightGBM's default seeds (lgb.train without `seed`) are replaced by
the run's seed. The folds have no randomness.

Behaviour on today's libraries (20.10/7), the same as the E71 check gives the original:
early stopping is a callback; under boosting_type 'dart' LightGBM 4 turns early stopping
off with a warning and the fold is predicted with every tree; `zero_list` names
ps_car_12 twice, which pandas 3 refuses on the left of an assignment, so the fill takes
each column once; the one training Dataset of the five final models (line 227) is kept
with its raw data (free_raw_data=False), because LightGBM 4 refuses to reuse a constructed
Dataset under another max_bin unless it can rebuild it. LightGBM 2.0 (the kernel's era)
kept early stopping under dart and the first set's bins for all five models (read in
the v2.0.10 source; the kernel's own version is not recorded): open question in check.json.

Not transferred: the printed ROC AUC of the folds (line 181, feeds nothing), the CSV
written at line 243, matplotlib (imported, never used).

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
normalized Gini (the competition's, the author's formula of lines 103–114); predictions
are labels at the training part's class share (20.10/5).
"""

import os
import random
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "ievgenvp/lgbm-custom-randomizedsearchcv-lb-283"
COMPETITION = "porto-seguro-safe-driver-prediction"
TASK = "binary"
TARGET = "target"
METRIC = "normalized_gini"
MSS_COLUMNS = ("ps_car_11_cat", "ps_calc_02", "ps_car_12")  # 20.10/4
# The search and the blend live inside the wrapper; mpfi moves these by name (PPS).
MODEL_PARAMS = ("n_iterations", "num_boost_round")
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))

ZERO_LIST = ['ps_ind_02_cat', 'ps_reg_03', 'ps_car_12', 'ps_car_12', 'ps_car_14']
MINUS_ONE = ['ps_ind_04_cat', 'ps_ind_05_cat', 'ps_car_01_cat', 'ps_car_02_cat',
             'ps_car_03_cat', 'ps_car_07_cat', 'ps_car_05_cat', 'ps_car_09_cat',
             'ps_car_11']
CAT_F = ['ps_ind_02_cat', 'ps_ind_05_cat', 'ps_car_01_cat', 'ps_car_02_cat',
         'ps_car_03_cat', 'ps_car_04_cat', 'ps_car_05_cat', 'ps_car_06_cat',
         'ps_car_07_cat', 'ps_car_08_cat', 'ps_car_09_cat', 'ps_car_10_cat',
         'ps_car_11_cat']
WEIGHTS = [0.4, 0.4, 0.1, 0.05, 0.05]


def gini(actual: Any, pred: Any) -> float:
    all_ = np.asarray(np.c_[actual, pred, np.arange(len(actual))], dtype=float)
    all_ = all_[np.lexsort((all_[:, 2], -1 * all_[:, 1]))]
    total_losses = all_[:, 0].sum()
    gini_sum = all_[:, 0].cumsum().sum() / total_losses
    gini_sum -= (len(actual) + 1) / 2.
    return float(gini_sum / len(actual))


def gini_normalized(a: Any, p: Any) -> float:
    return gini(a, p) / gini(a, a)


class AuthorFeatures(BaseEstimator, TransformerMixin):
    """Lines 30–100 over every row at once, as the author's train/test concatenation."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorFeatures":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.replace(-1, np.nan)
        df[MINUS_ONE] = df[MINUS_ONE].fillna(-1)
        # pandas 3 refuses the author's duplicated 'ps_car_12' on the left of the assignment.
        zero_list = list(dict.fromkeys(ZERO_LIST))
        df[zero_list] = df[zero_list].fillna(0)
        df = df.drop(['id'], axis=1).reset_index(drop=True)
        for i in CAT_F:
            d = pd.get_dummies(df[i], prefix=i, prefix_sep='_')
            df = df.drop(i, axis=1)
            df = df.merge(d, right_index=True, left_index=True)
        return df


def _draw(rng: random.Random) -> dict[str, Any]:
    """Line 140–152, the draws in the author's order."""
    return {'num_leaves': rng.choice([27, 31, 61, 81, 127, 197, 231, 275, 302]),
            'bagging_fraction': rng.choice([0.5, 0.7, 0.8, 0.9]),
            'learning_rate': rng.choice([0.001, 0.005, 0.01, 0.05, 0.1, 0.3, 0.5]),
            'min_data': rng.choice([300, 400, 450, 500, 550, 650]),
            'is_unbalance': rng.choice([True, False]),
            'max_bin': rng.choice([3, 5, 10, 12, 18, 20, 22]),
            'boosting_type': rng.choice(['gbdt', 'dart']),
            'bagging_freq': rng.choice([3, 9, 11, 15, 17, 23, 31]),
            'max_depth': rng.choice([3, 4, 5, 6, 7, 9, 11]),
            'feature_fraction': rng.choice([0.5, 0.7, 0.8, 0.9]),
            'lambda_l1': rng.choice([0, 10, 20, 30, 40]),
            'objective': 'binary',
            'metric': 'auc'}


class SearchedLightGBMBlend(ClassifierMixin, BaseEstimator):
    """Lines 117–242: the random search over 5 stratified folds, then the top-5 blend."""

    def __init__(self, n_iterations: int = 7, top_n: int = 5, num_boost_round: int = 10,
                 random_state: int = 0) -> None:
        self.n_iterations = n_iterations
        self.top_n = top_n
        self.num_boost_round = num_boost_round
        self.random_state = random_state

    def _params(self, drawn: dict[str, Any]) -> dict[str, Any]:
        return {**drawn, "seed": self.random_state, "num_threads": N_JOBS, "verbose": -1}

    def fit(self, X: pd.DataFrame, y: Any) -> "SearchedLightGBMBlend":
        X = X.reset_index(drop=True)
        Y = pd.Series(np.asarray(y)).reset_index(drop=True)
        self.classes_ = np.unique(Y)
        rng = random.Random(self.random_state)
        skf = StratifiedKFold(n_splits=5)
        gini_mean, dict_list = [], []
        for _ in range(self.n_iterations):
            param_dist = _draw(rng)
            gini_norm = []
            for train_index, test_index in skf.split(X, Y):
                lgb_train = lgb.Dataset(X.iloc[train_index], Y.iloc[train_index], free_raw_data=True)
                lgb_val = lgb.Dataset(X.iloc[test_index], Y.iloc[test_index], reference=lgb_train,
                                      free_raw_data=True)
                gbm = lgb.train(self._params(param_dist), lgb_train,
                                num_boost_round=self.num_boost_round, valid_sets=lgb_val,
                                callbacks=[lgb.early_stopping(5, verbose=False)])
                y_pred = gbm.predict(X.iloc[test_index], num_iteration=gbm.best_iteration)
                gini_norm.append(gini_normalized(Y.iloc[test_index], y_pred))
            gini_mean.append(np.asarray(gini_norm).mean())
            dict_list.append(param_dist)
        results_pd = pd.DataFrame({"gini_mean": gini_mean, "parameters": dict_list})
        results_pd.sort_values("gini_mean", ascending=False, axis=0, inplace=True)
        top_pd = results_pd.head(self.top_n)
        self.models_ = []
        lgb_s = lgb.Dataset(X, Y, free_raw_data=False)
        for i in range(self.top_n):
            self.models_.append(lgb.train(self._params(top_pd['parameters'].values[i]), lgb_s,
                                          num_boost_round=self.num_boost_round))
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        target = np.zeros(len(X))
        for model, weight in zip(self.models_, WEIGHTS):
            target = np.add(target, model.predict(X) * weight)
        return np.column_stack([1 - target, target])

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.classes_[(self.predict_proba(X)[:, 1] >= 0.5).astype(int)]


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    return Pipeline([("features", AuthorFeatures()), ("model", SearchedLightGBMBlend())])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    train, held = frame.loc[~test], frame.loc[test]
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    prepare, model = pipeline[:-1], pipeline.steps[-1][1]
    features = prepare.fit_transform(pd.concat([train, held]).drop(columns=[TARGET]))
    fit_rows, held_rows = features.iloc[:len(train)], features.iloc[len(train):]
    model.fit(fit_rows, train[TARGET].to_numpy())
    probabilities = model.predict_proba(held_rows)[:, 1]
    metric = gini_normalized(held[TARGET].to_numpy(), probabilities)
    labels = kaggle.labels_at_share(probabilities, float(train[TARGET].mean()))
    return RunResult(float(metric), held.index.to_numpy(), labels)
