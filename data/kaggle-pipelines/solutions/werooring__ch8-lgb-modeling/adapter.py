"""CES adapter: Kaggle kernel werooring/ch8-lgb-modeling (E70).

porto-seguro-safe-driver-prediction: whether a driver files a claim next year. The
notebook's model re-expressed as a scikit-learn Pipeline; the notebook is not executed.
Cell numbers are those of ch8-lgb-modeling.ipynb.

  features — the author's feature code over the training part and the holdout together,
             as the notebook does over train and test (cells 5–18): one-hot encoding of
             every column whose name holds "cat" (cell 7), the count of -1 values per row
             (cell 9), the columns that are neither "cat" nor "calc" (cell 10), mix_ind,
             the string join of every "ind" column (cell 11), the count of each value of
             every "cat" column and of mix_ind over all rows (cell 13), the drop of
             ps_ind_14, ps_ind_10_bin–ps_ind_13_bin and ps_car_14 (cell 16), and a CSR
             matrix of the remaining columns, the counts and the one-hot block (cell 16).
             The training part comes first, the holdout after (`first_part` rows), as
             train and test in the author's concat.
  model    — inside fit (cells 20–38): Bayesian optimisation (bayes_opt, 3 random and 6
             guided points, random_state 0 + seed) of num_leaves, lambda_l1, lambda_l2,
             feature_fraction, bagging_fraction, min_child_samples and min_child_weight of
             a LightGBM gbdt (binary, lr 0.005, bagging_freq 1, force_row_wise, seed
             1991 + seed), each point scored by normalized Gini on a 20 % split
             (random_state 0, the author's) after up to 2500 rounds stopping after 300
             (the author's gini feval and the default binary_logloss); then the best
             point fitted on five stratified folds (shuffle, random_state 1991, the
             author's), each stopping on its own fold; the holdout score is the mean of
             the five boosters' predictions (cell 38, oof_test_preds).

LightGBM 4 takes early stopping as a callback (lgb.early_stopping(300)), not as
early_stopping_rounds; predict() uses the best iteration, as today's LightGBM does.
Not carried over: printing of mix_ind and of the count names (cells 12, 14), the
out-of-fold Gini print (cell 39), the submission file (cell 41).

Seeds: the author fixes 0 on the search's split and on the search, 1991 on the booster and
the folds. The split and the folds stay fixed; the search and the booster take the
author's seed plus the run's seed, so seed 0 is the author's run.

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
normalized Gini (the competition's, the author's eval_gini), predictions are labels at the
training part's class share (20.10/5).

Data: the competition's training frame as check-data built it (E65), cached as
<data_dir>/frame.parquet on first load.
"""

import os
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from bayes_opt import BayesianOptimization
from scipy import sparse
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "werooring/ch8-lgb-modeling"
COMPETITION = "porto-seguro-safe-driver-prediction"
TASK = "binary"
TARGET = "target"
KEY = "id"
METRIC = "normalized_gini"
MSS_COLUMNS = ("ps_car_11_cat", "ps_calc_02", "ps_car_12")  # 20.10/4
# The search and the boosters are built in fit; these are the search's own sizes.
MODEL_PARAMS = ("init_points", "n_iter")
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))

DROP_FEATURES = ['ps_ind_14', 'ps_ind_10_bin', 'ps_ind_11_bin',
                 'ps_ind_12_bin', 'ps_ind_13_bin', 'ps_car_14']
PARAM_BOUNDS = {'num_leaves': (30, 40),
                'lambda_l1': (0.7, 0.9),
                'lambda_l2': (0.9, 1),
                'feature_fraction': (0.6, 0.7),
                'bagging_fraction': (0.6, 0.9),
                'min_child_samples': (6, 10),
                'min_child_weight': (10, 40)}


def eval_gini(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    assert y_true.shape == y_pred.shape
    n_samples = y_true.shape[0]
    L_mid = np.linspace(1 / n_samples, 1, n_samples)
    pred_order = y_true[y_pred.argsort()]
    L_pred = np.cumsum(pred_order) / np.sum(pred_order)
    G_pred = np.sum(L_mid - L_pred)
    true_order = y_true[y_true.argsort()]
    L_true = np.cumsum(true_order) / np.sum(true_order)
    G_true = np.sum(L_mid - L_true)
    return G_pred / G_true


def gini(preds: np.ndarray, dtrain: lgb.Dataset) -> tuple[str, float, bool]:
    labels = dtrain.get_label()
    return 'gini', eval_gini(labels, preds), True


class AuthorFeatures(BaseEstimator, TransformerMixin):
    """Cells 5–16 over every row at once, as the notebook does over train and test."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorFeatures":
        return self

    def transform(self, X: pd.DataFrame) -> sparse.csr_matrix:
        all_data = X.drop(columns=[KEY, TARGET], errors="ignore").reset_index(drop=True)
        all_features = all_data.columns
        cat_features = [feature for feature in all_features if 'cat' in feature]
        encoded_cat_matrix = OneHotEncoder().fit_transform(all_data[cat_features])
        all_data['num_missing'] = (all_data == -1).sum(axis=1)
        remaining_features = [feature for feature in all_features
                              if ('cat' not in feature and 'calc' not in feature)]
        remaining_features.append('num_missing')
        ind_features = [feature for feature in all_features if 'ind' in feature]
        is_first_feature = True
        for ind_feature in ind_features:
            if is_first_feature:
                all_data['mix_ind'] = all_data[ind_feature].astype(str) + '_'
                is_first_feature = False
            else:
                all_data['mix_ind'] += all_data[ind_feature].astype(str) + '_'
        cat_count_features = []
        for feature in cat_features + ['mix_ind']:
            val_counts_dict = all_data[feature].value_counts().to_dict()
            all_data[f'{feature}_count'] = all_data[feature].apply(lambda x: val_counts_dict[x])
            cat_count_features.append(f'{feature}_count')
        all_data_remaining = all_data[remaining_features + cat_count_features].drop(DROP_FEATURES, axis=1)
        return sparse.hstack([sparse.csr_matrix(all_data_remaining), encoded_cat_matrix], format='csr')


class BayesTunedLightGBM(ClassifierMixin, BaseEstimator):
    """Cells 24–38: the Bayesian search on a fixed split, then five boosters on fixed folds."""

    def __init__(self, init_points: int = 3, n_iter: int = 6, random_state: int = 0) -> None:
        self.init_points = init_points
        self.n_iter = n_iter
        self.random_state = random_state

    def fit(self, X: sparse.csr_matrix, y: Any) -> "BayesTunedLightGBM":
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        X_train, X_valid, y_train, y_valid = train_test_split(X, y, test_size=0.2, random_state=0)
        bayes_dtrain = lgb.Dataset(X_train, y_train)
        bayes_dvalid = lgb.Dataset(X_valid, y_valid)
        fixed_params = {'objective': 'binary',
                        'learning_rate': 0.005,
                        'bagging_freq': 1,
                        'force_row_wise': True,
                        'random_state': 1991 + self.random_state,
                        'num_threads': N_JOBS}

        def eval_function(num_leaves: float, lambda_l1: float, lambda_l2: float,
                          feature_fraction: float, bagging_fraction: float,
                          min_child_samples: float, min_child_weight: float) -> float:
            params = {'num_leaves': int(round(num_leaves)),
                      'lambda_l1': lambda_l1,
                      'lambda_l2': lambda_l2,
                      'feature_fraction': feature_fraction,
                      'bagging_fraction': bagging_fraction,
                      'min_child_samples': int(round(min_child_samples)),
                      'min_child_weight': min_child_weight,
                      'feature_pre_filter': False}
            params.update(fixed_params)
            lgb_model = lgb.train(params=params, train_set=bayes_dtrain, num_boost_round=2500,
                                  valid_sets=bayes_dvalid, feval=gini,
                                  callbacks=[lgb.early_stopping(300, verbose=False)])
            return eval_gini(y_valid, lgb_model.predict(X_valid))

        optimizer = BayesianOptimization(f=eval_function, pbounds=PARAM_BOUNDS,
                                         random_state=0 + self.random_state, verbose=0)
        optimizer.maximize(init_points=self.init_points, n_iter=self.n_iter)
        max_params = dict(optimizer.max['params'])
        max_params['num_leaves'] = int(round(max_params['num_leaves']))
        max_params['min_child_samples'] = int(round(max_params['min_child_samples']))
        max_params.update(fixed_params)
        self.params_ = max_params

        folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=1991)
        self.boosters_ = []
        for train_idx, valid_idx in folds.split(X, y):
            dtrain = lgb.Dataset(X[train_idx], y[train_idx])
            dvalid = lgb.Dataset(X[valid_idx], y[valid_idx])
            self.boosters_.append(lgb.train(params=max_params, train_set=dtrain, num_boost_round=2500,
                                            valid_sets=dvalid, feval=gini,
                                            callbacks=[lgb.early_stopping(300, verbose=False)]))
        return self

    def predict_proba(self, X: sparse.csr_matrix) -> np.ndarray:
        positive = np.zeros(X.shape[0])
        for booster in self.boosters_:
            positive += booster.predict(X) / len(self.boosters_)
        return np.column_stack([1 - positive, positive])

    def predict(self, X: sparse.csr_matrix) -> np.ndarray:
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
    return Pipeline([("features", AuthorFeatures()), ("model", BayesTunedLightGBM())])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    train, held = frame.loc[~test], frame.loc[test]
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    prepare, model = pipeline[:-1], pipeline.steps[-1][1]
    features = prepare.fit_transform(pd.concat([train, held]).drop(columns=[TARGET]))
    model.fit(features[:len(train)], train[TARGET].to_numpy())
    scores = model.predict_proba(features[len(train):])[:, 1]
    metric = eval_gini(held[TARGET].to_numpy(), scores)
    labels = kaggle.labels_at_share(scores, float(train[TARGET].mean()))
    return RunResult(float(metric), held.index.to_numpy(), labels)
