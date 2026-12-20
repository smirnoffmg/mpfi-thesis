"""CES adapter: Kaggle kernel xiaozhouwang/2nd-place-lightgbm-solution (E70, 03.11.2026).

porto-seguro-safe-driver-prediction: whether a driver files a claim within a year. The
author's script (Python 2) re-expressed as a scikit-learn Pipeline; the script is not
executed. Line numbers are those of 2nd-place-lightgbm-solution.py.

  features — lines 58–104, kept as written: the features are every column but id and
             target; cat_features are the `_cat` columns, num_features every column
             without "cat" or "calc" in its name plus `missing`, the count of -1 in the
             row (lines 64–66). Each cat column label encoded with the codes of train
             (lines 68–72), the codes one-hot encoded (lines 74–77, fitted on train;
             the codes are 0..k-1, so the old OneHotEncoder and today's give the same
             columns). `new_ind` is the `ps_ind_` columns, after encoding, joined as
             strings with "_" (lines 79–88). Each cat column and new_ind gets its count
             over train and test together (lines 90–95), so the step is fitted on every
             row at once, the training part first and the holdout after
             (`first_part` rows), as the author concatenates train and test.
             Output: num_features, the counts, then the one-hot columns (lines 97–98).
  model    — lines 100–158: the columns as one CSR matrix (lines 100–101); for each of 16
             LightGBM seeds (`params['seed'] = s`), five StratifiedKFold folds (shuffle,
             random_state 218) of the rows it is trained on; on each fold a LightGBM
             booster (binary gbdt, lr 0.1, 15 leaves, max_bin 256, feature_fraction 0.6,
             min_child_samples 10, min_child_weight 150, min_split_gain 0, subsample 0.9,
             up to 10000 rounds) stopping after 100 rounds without a better
             binary_logloss or normalized Gini (`evalerror`) on the other fold, predicting
             at its best iteration. The score is the mean over the five folds, averaged
             over the 16 seeds, in the author's order of additions and divisions.

Kept as written: the parameters dart takes (drop_rate, max_drop) do nothing under gbdt;
subsample without bagging_freq draws no bags; the variable min_data_in_leaf = 2000 never
reaches params, so min_child_samples 10 is what LightGBM gets.

Seeds: the model seed r moves every random step the author seeds: LightGBM seed s + r
and the folds' random_state 218 + r; at r = 0 they are the author's.

Behaviour on today's libraries (20.10/7), the same as the E71 check gives the original:
LightGBM takes early stopping as a callback (`early_stopping_rounds`, `verbose_eval`
are gone from lgb.train), and the Python 2 `print` statements and `xrange` are Python 3.

Not carried over: the out-of-fold predictions and scores of the training part
(cv_train, fold_scores, x_score — printed and written to lgbm3_cv_avg.csv, they do not
reach the test prediction), the flags cv_only/save_cv/full_train (only cv_only is
read, and it is True), the submission file.

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
ROC AUC (the competition's normalized Gini is 2·AUC − 1), predictions are labels at the
training part's class share (20.10/5).

Data: the competition's training frame as check-data built it (E65), cached as
<data_dir>/frame.parquet on first load.
"""

import os
from pathlib import Path
from typing import Any

import lightgbm as lgbm
import numpy as np
import pandas as pd
from scipy import sparse as ssp
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "xiaozhouwang/2nd-place-lightgbm-solution"
COMPETITION = "porto-seguro-safe-driver-prediction"
TASK = "binary"
TARGET = "target"
METRIC = "roc_auc"
MSS_COLUMNS = ("ps_car_11_cat", "ps_calc_02", "ps_car_12")  # 20.10/4
# The LightGBM settings live inside the seed-and-fold wrapper; mpfi moves them by name (PPS).
MODEL_PARAMS = ("num_leaves", "feature_fraction")
SPLIT_SEED = kaggle.SPLIT_SEED
KEY = "id"

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))

PARAMS = {"objective": "binary", "boosting_type": "gbdt", "learning_rate": 0.1,
          "max_bin": 256, "verbosity": 0, "drop_rate": 0.1, "is_unbalance": False,
          "max_drop": 50, "min_child_samples": 10, "min_child_weight": 150,
          "min_split_gain": 0, "subsample": 0.9}


def gini(y_true: Any, y_pred: Any) -> float:
    """Lines 11–31, as written."""
    assert y_true.shape == y_pred.shape
    n_samples = y_true.shape[0]
    arr = np.array([y_true, y_pred]).transpose()
    true_order = arr[arr[:, 0].argsort()][::-1, 0]
    pred_order = arr[arr[:, 1].argsort()][::-1, 0]
    L_true = np.cumsum(true_order) * 1. / np.sum(true_order)
    L_pred = np.cumsum(pred_order) * 1. / np.sum(pred_order)
    L_ones = np.linspace(1 / n_samples, 1, n_samples)
    G_true = np.sum(L_ones - L_true)
    G_pred = np.sum(L_ones - L_pred)
    return float(G_pred * 1. / G_true)


def evalerror(preds: np.ndarray, dtrain: lgbm.Dataset) -> tuple[str, float, bool]:
    labels = dtrain.get_label()
    return 'gini', gini(labels, preds), True


class AuthorFeatures(BaseEstimator, TransformerMixin):
    """Lines 58–98 over every row: encoders fitted on the training part, counts over both."""

    def __init__(self, first_part: int = 0) -> None:
        self.first_part = first_part

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorFeatures":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        cut = self.first_part or len(X)
        train = X.iloc[:cut].reset_index(drop=True).copy()
        test = X.iloc[cut:].reset_index(drop=True).copy()
        feature_names = [c for c in X.columns if c not in (KEY, TARGET)]
        cat_features = [c for c in feature_names if ('cat' in c and 'count' not in c)]
        num_features = [c for c in feature_names if ('cat' not in c and 'calc' not in c)]

        train['missing'] = (train == -1).sum(axis=1).astype(float)
        test['missing'] = (test == -1).sum(axis=1).astype(float)
        num_features.append('missing')

        for c in cat_features:
            le = LabelEncoder()
            le.fit(train[c])
            train[c] = le.transform(train[c])
            if len(test):
                test[c] = le.transform(test[c])

        enc = OneHotEncoder()
        enc.fit(train[cat_features])
        names = list(enc.get_feature_names_out(cat_features))
        X_cat = enc.transform(train[cat_features]).toarray()
        X_t_cat = enc.transform(test[cat_features]).toarray() if len(test) else np.zeros((0, len(names)))

        ind_features = [c for c in feature_names if 'ind' in c]
        for part in (train, test):
            part['new_ind'] = part[ind_features[0]].astype(str) + '_'
            for c in ind_features[1:]:
                part['new_ind'] += part[c].astype(str) + '_'

        cat_count_features = []
        for c in cat_features + ['new_ind']:
            d = pd.concat([train[c], test[c]]).value_counts().to_dict()
            train['%s_count' % c] = train[c].apply(lambda x: d.get(x, 0))
            test['%s_count' % c] = test[c].apply(lambda x: d.get(x, 0))
            cat_count_features.append('%s_count' % c)

        columns = num_features + cat_count_features
        parts = [
            pd.concat([part[columns].astype(float).reset_index(drop=True),
                       pd.DataFrame(onehot, columns=names)], axis=1)
            for part, onehot in ((train, X_cat), (test, X_t_cat))
        ]
        out = pd.concat(parts, ignore_index=True) if len(test) else parts[0]
        out.index = X.index
        return out


class SeedFoldLightGBM(ClassifierMixin, BaseEstimator):
    """Lines 100–153: 16 seeds × 5 folds of LightGBM, each stopping on its other fold."""

    def __init__(self, n_seeds: int = 16, n_folds: int = 5, num_leaves: int = 15,
                 feature_fraction: float = 0.6, num_boost_round: int = 10000,
                 random_state: int = 0) -> None:
        self.n_seeds = n_seeds
        self.n_folds = n_folds
        self.num_leaves = num_leaves
        self.feature_fraction = feature_fraction
        self.num_boost_round = num_boost_round
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y: Any) -> "SeedFoldLightGBM":
        X = ssp.csr_matrix(np.asarray(X, dtype=float))
        train_label = np.asarray(y)
        self.classes_ = np.unique(train_label)
        kfold = StratifiedKFold(n_splits=self.n_folds, shuffle=True,
                                random_state=218 + self.random_state)
        params = {**PARAMS, "num_leaves": self.num_leaves,
                  "feature_fraction": self.feature_fraction, "num_threads": N_JOBS}
        self.boosters_ = []
        for s in range(self.n_seeds):
            params['seed'] = s + self.random_state
            fold_boosters = []
            for train_fold, validate in kfold.split(X, train_label):
                dtrain = lgbm.Dataset(X[train_fold, :], train_label[train_fold])
                dvalid = lgbm.Dataset(X[validate, :], train_label[validate], reference=dtrain)
                bst = lgbm.train(dict(params), dtrain, self.num_boost_round, valid_sets=dvalid,
                                 feval=evalerror,
                                 callbacks=[lgbm.early_stopping(100, verbose=False)])
                fold_boosters.append(bst)
            self.boosters_.append(fold_boosters)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        X_test = ssp.csr_matrix(np.asarray(X, dtype=float))
        final_cv_pred = np.zeros(X_test.shape[0])
        for fold_boosters in self.boosters_:
            cv_pred = np.zeros(X_test.shape[0])
            for bst in fold_boosters:
                cv_pred += bst.predict(X_test, num_iteration=bst.best_iteration)
            cv_pred /= self.n_folds
            final_cv_pred += cv_pred
        score = final_cv_pred / float(self.n_seeds)
        return np.column_stack([1 - score, score])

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
    return Pipeline([("features", AuthorFeatures()), ("model", SeedFoldLightGBM())])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    train, held = frame.loc[~test], frame.loc[test]
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    if "features" in pipeline.named_steps:
        pipeline.set_params(features__first_part=len(train))
    prepare, model = pipeline[:-1], pipeline.steps[-1][1]
    features = prepare.fit_transform(pd.concat([train, held]).drop(columns=[TARGET]))
    fit_rows, held_rows = features.iloc[:len(train)], features.iloc[len(train):]
    model.fit(fit_rows, train[TARGET].to_numpy())
    probabilities = model.predict_proba(held_rows)[:, 1]
    metric = roc_auc_score(held[TARGET], probabilities)
    labels = kaggle.labels_at_share(probabilities, float(train[TARGET].mean()))
    return RunResult(float(metric), held.index.to_numpy(), labels)
