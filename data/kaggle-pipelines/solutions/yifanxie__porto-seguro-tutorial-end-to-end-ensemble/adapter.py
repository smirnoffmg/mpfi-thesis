"""CES adapter: Kaggle kernel yifanxie/porto-seguro-tutorial-end-to-end-ensemble (E70, 01.11.2026).

porto-seguro-safe-driver-prediction: whether a driver files an insurance claim. The
notebook's three-level stack re-expressed as a scikit-learn Pipeline; the notebook is
not executed. Cell numbers are those of porto-seguro-tutorial-end-to-end-ensemble.ipynb.

  features — the author's encoding, kept as written (cells 6–16): frequency of each level
             of six _cat columns counted on train and merged into both parts, levels unseen
             in train 0 (cells 6, 8); binary codes of five _cat columns, -1 first replaced
             by one past the larger of the two parts' maxima, codes over the union of both
             parts' levels (cells 10, 12); ps_calc_* dropped (cells 14, 16, the second a
             no-op); id and target dropped (cell 30). The binary codes see train and test
             together, so the step is fitted on every row at once: the training part
             first, the holdout after (`first_part` rows).
  model    — the stack over one StratifiedKFold(5, shuffle, random_state 2017) used at
             every level (cell 32); each model is fitted on four folds, its out-of-fold
             predictions on the fifth become the next level's train, its test predictions
             averaged over the five folds the next level's test (cells 22, 26, 28).
             Level 1 (cells 35–46): RandomForest 200 trees depth 7 min_samples_split 5,
             a second RandomForest 100 trees depth 5 (the author's "extra tree" is a
             RandomForestClassifier), LogisticRegression C 0.5 and BernoulliNB on
             fold-standardised columns, xgboost hist (eta 0.1, depth 5, min_child_weight 10,
             gamma 0.7, subsample 0.76, colsample_bytree 0.95, seed 0) stopping after 50
             rounds on validation AUC, LightGBM dart (22 leaves, depth 5, lr 0.1,
             feature_fraction 0.6894, bagging 0.4218 every round, max_drop 5, drop_rate
             0.0123, min_data_in_leaf 10, min_sum_hessian 20, l1 1, l2 0.01) with five _cat
             columns categorical, up to 4000 rounds; boosters give probabilities.
             Level 2 on the six level-1 columns (cells 50–62): xgboost as above and LightGBM
             without categoricals, both turning each fold's predictions into ranks / n
             (cell 24), RandomForest as above and LogisticRegression on standardised columns.
             Level 3 on the four level-2 columns (cells 65–70): xgboost depth 2 with ranks
             and LogisticRegression; the submission is their mean (cell 76).

The model seed shifts every seed of the author's: the folds (2017 + seed), the forests
and logistic regressions (random_state), xgboost (seed) and LightGBM's default seeds
(data 1, feature_fraction 2, bagging 3, drop 4, objective 5, extra 6); at seed 0 they
are the author's.

Behaviour on today's libraries (20.10/7), the same as the E71 check gives the original:
LogisticRegression solves with lbfgs (liblinear in 2017's scikit-learn); xgboost scores
the validation fold with the best iteration (ntree_limit is now iteration_range) and the
test part, as the author wrote, with every tree; LightGBM 4 takes early stopping as a
callback and ignores it in dart mode, so every booster runs its 4000 rounds. The
frequency columns get flat names (cell 6 names them through a one-level MultiIndex, which
pandas 3 refuses); their values are the same. Forests and boosters run on CES_N_JOBS
threads, by default the author's 6, at which the E71 check ran.

Not carried over: the listing of ../input (cell 0), train.head (cell 18), the level-2
xgboost without ranks (cell 52, overwritten by cell 54), the training-score print
(cell 74), the submission file (cell 76).

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
ROC AUC, predictions are labels at the training part's class share (20.10/5).
"""

import os
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin, clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.naive_bayes import BernoulliNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "yifanxie/porto-seguro-tutorial-end-to-end-ensemble"
COMPETITION = "porto-seguro-safe-driver-prediction"
TASK = "binary"
TARGET = "target"
METRIC = "roc_auc"
MSS_COLUMNS = ("ps_car_11_cat", "ps_calc_02", "ps_car_12")  # 20.10/4
# The boosters are built inside the stack, out of mpfi's sight; it moves these by name (PPS).
MODEL_PARAMS = ("xgb_max_depth", "lgb_num_leaves")
SPLIT_SEED = kaggle.SPLIT_SEED

# The author runs every booster on 6 threads; CES_N_JOBS overrides.
N_JOBS = int(os.environ.get("CES_N_JOBS", "6"))

FREQ_COLS = ['ps_ind_02_cat', 'ps_car_04_cat', 'ps_car_09_cat',
             'ps_ind_05_cat', 'ps_car_01_cat', 'ps_car_11_cat']
BIN_COLS = ['ps_ind_02_cat', 'ps_car_04_cat', 'ps_car_09_cat', 'ps_ind_05_cat', 'ps_car_01_cat']
DROP = ['id']
XGB_PARAMS = {"booster": "gbtree", "objective": "binary:logistic", "tree_method": "hist",
              "eval_metric": "auc", "eta": 0.1, "max_depth": 5, "min_child_weight": 10,
              "gamma": 0.70, "subsample": 0.76, "colsample_bytree": 0.95, "seed": 0}
LGB_PARAMS = {'task': 'train', 'boosting_type': 'dart', 'objective': 'binary', 'metric': {'auc'},
              'num_leaves': 22, 'min_sum_hessian_in_leaf': 20, 'max_depth': 5,
              'learning_rate': 0.1, 'feature_fraction': 0.6894, 'bagging_fraction': 0.4218,
              'max_drop': 5, 'drop_rate': 0.0123, 'min_data_in_leaf': 10, 'bagging_freq': 1,
              'lambda_l1': 1, 'lambda_l2': 0.01, 'verbose': -1}
LGB_DEFAULT_SEEDS = {'data_random_seed': 1, 'feature_fraction_seed': 2, 'bagging_seed': 3,
                     'drop_seed': 4, 'objective_seed': 5, 'extra_seed': 6}


def _freq_encoding(cols: list[str], train_df: pd.DataFrame,
                   test_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    result_train, result_test = [], []
    for col in cols:
        freq = train_df[col].value_counts().rename(col + '_freq').reset_index()
        temp_train = pd.merge(train_df[[col]], freq, how='left', on=col).drop([col], axis=1)
        temp_test = pd.merge(test_df[[col]], freq, how='left', on=col).drop([col], axis=1)
        temp_test = temp_test.fillna(0)
        temp_test[col + '_freq'] = temp_test[col + '_freq'].astype(np.int32)
        result_train.append(temp_train)
        result_test.append(temp_test)
    return pd.concat(result_train, axis=1), pd.concat(result_test, axis=1)


def _binary_encoding(train_df: pd.DataFrame, test_df: pd.DataFrame,
                     feat: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    feat_max = max(train_df[feat].max(), test_df[feat].max())
    train_df.loc[train_df[feat] == -1, feat] = feat_max + 1
    test_df.loc[test_df[feat] == -1, feat] = feat_max + 1
    union_val = np.union1d(train_df[feat].unique(), test_df[feat].unique())
    max_bin_len = len("{0:b}".format(union_val.max()))
    bin_df = pd.DataFrame({feat: union_val})
    feat_bin = bin_df[feat].apply(lambda x: "{0:b}".format(x).zfill(max_bin_len))
    splitted = feat_bin.apply(lambda x: pd.Series(list(x)).astype(np.uint8))
    splitted.columns = [feat + '_bin_' + str(x) for x in splitted.columns]
    bin_df = bin_df.join(splitted)
    return (pd.merge(train_df, bin_df, how='left', on=[feat]),
            pd.merge(test_df, bin_df, how='left', on=[feat]))


class AuthorFeatures(BaseEstimator, TransformerMixin):
    """Cells 6–16 and 30 over every row; train and test are the first and the rest."""

    def __init__(self, first_part: int = 0) -> None:
        self.first_part = first_part

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorFeatures":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.reset_index(drop=True)
        cut = self.first_part if 0 < self.first_part < len(X) else len(X)
        train = X.iloc[:cut].reset_index(drop=True)
        test = X.iloc[cut:].reset_index(drop=True) if cut < len(X) else train.copy()
        train_freq, test_freq = _freq_encoding(FREQ_COLS, train, test)
        train = pd.concat([train, train_freq], axis=1)
        test = pd.concat([test, test_freq], axis=1)
        for feat in BIN_COLS:
            train, test = _binary_encoding(train, test, feat)
        parts = [train, test] if cut < len(X) else [train]
        out = pd.concat(parts, ignore_index=True)
        out = out.drop(columns=out.columns[out.columns.str.startswith('ps_calc_')])
        return out.drop(columns=DROP)


def _rank(prediction: np.ndarray) -> np.ndarray:
    return (pd.Series(prediction).rank() / len(prediction)).to_numpy()


def _sklearn_level(clf: Any, x: pd.DataFrame, y: np.ndarray, folds: list[Any],
                   scale: bool) -> tuple[np.ndarray, list[Any]]:
    """Cell 22, train side: out-of-fold probabilities and the fold models."""
    oof = np.zeros(x.shape[0])
    models = []
    for train_index, val_index in folds:
        x_fit, x_val = x.loc[train_index, :].values, x.loc[val_index, :].values
        scaler = StandardScaler().fit(x_fit) if scale else None
        if scaler is not None:
            x_fit, x_val = scaler.transform(x_fit), scaler.transform(x_val)
        model = clone(clf).fit(x_fit, y[train_index])
        oof[val_index] += model.predict_proba(x_val)[:, 1]
        models.append((scaler, model))
    return oof, models


def _sklearn_test(models: list[Any], x: pd.DataFrame) -> np.ndarray:
    pred = np.zeros(x.shape[0])
    for scaler, model in models:
        values = scaler.transform(x.values) if scaler is not None else x.values
        pred += model.predict_proba(values)[:, 1]
    return pred / len(models)


def _xgb_level(params: dict[str, Any], x: pd.DataFrame, y: np.ndarray, folds: list[Any],
               use_rank: bool) -> tuple[np.ndarray, list[Any]]:
    """Cell 26, train side."""
    oof = np.zeros(x.shape[0])
    models = []
    for train_index, val_index in folds:
        d_train = xgb.DMatrix(x.loc[train_index, :], label=y[train_index])
        d_val = xgb.DMatrix(x.loc[val_index, :], label=y[val_index])
        bst = xgb.train(params, d_train, num_boost_round=4000,
                        evals=[(d_train, 'train'), (d_val, 'val')], verbose_eval=False,
                        early_stopping_rounds=50)
        val_pred = bst.predict(d_val, iteration_range=(0, bst.best_iteration + 1))
        oof[val_index] += _rank(val_pred) if use_rank else val_pred
        models.append(bst)
    return oof, models


def _lgb_level(params: dict[str, Any], x: pd.DataFrame, y: np.ndarray, folds: list[Any],
               cat_cols: list[str], use_rank: bool) -> tuple[np.ndarray, list[Any]]:
    """Cell 28, train side."""
    oof = np.zeros(x.shape[0])
    models = []
    for train_index, val_index in folds:
        x_fit, x_val = x.loc[train_index, :], x.loc[val_index, :]
        if cat_cols:
            lgb_train = lgb.Dataset(x_fit, y[train_index], categorical_feature=cat_cols)
            lgb_val = lgb.Dataset(x_val, y[val_index], reference=lgb_train,
                                  categorical_feature=cat_cols)
        else:
            lgb_train = lgb.Dataset(x_fit, y[train_index])
            lgb_val = lgb.Dataset(x_val, y[val_index], reference=lgb_train)
        gbm = lgb.train(params, lgb_train, num_boost_round=4000, valid_sets=lgb_val,
                        callbacks=[lgb.early_stopping(30, verbose=False)])
        val_pred = gbm.predict(x_val)
        oof[val_index] += _rank(val_pred) if use_rank else val_pred
        models.append(gbm)
    return oof, models


def _booster_test(models: list[Any], x: Any, use_rank: bool) -> np.ndarray:
    pred = np.zeros(x.shape[0])
    for model in models:
        p = model.predict(xgb.DMatrix(x) if isinstance(model, xgb.Booster) else x)
        pred += _rank(p) if use_rank else p
    return pred / len(models)


class ThreeLevelStack(ClassifierMixin, BaseEstimator):
    """Cells 22–76: level-1 out-of-fold predictions, two levels stacked on them, a mean."""

    def __init__(self, n_folds: int = 5, xgb_max_depth: int = 5, lgb_num_leaves: int = 22,
                 random_state: int = 0) -> None:
        self.n_folds = n_folds
        self.xgb_max_depth = xgb_max_depth
        self.lgb_num_leaves = lgb_num_leaves
        self.random_state = random_state

    def _params(self) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
        seed = self.random_state
        xgb_params = {**XGB_PARAMS, "max_depth": self.xgb_max_depth, "seed": seed,
                      "nthread": N_JOBS}
        xgb_lv3 = {**xgb_params, "max_depth": 2}
        lgb_params = {**LGB_PARAMS, "num_leaves": self.lgb_num_leaves, "num_threads": N_JOBS,
                      **{k: v + seed for k, v in LGB_DEFAULT_SEEDS.items()}}
        return xgb_params, xgb_lv3, lgb_params

    def _sklearn(self) -> dict[str, tuple[Any, bool]]:
        seed = self.random_state
        return {
            'rf': (RandomForestClassifier(n_estimators=200, n_jobs=N_JOBS, min_samples_split=5,
                                          max_depth=7, criterion='gini', random_state=seed), False),
            'et': (RandomForestClassifier(n_estimators=100, n_jobs=N_JOBS, min_samples_split=5,
                                          max_depth=5, criterion='gini', random_state=seed), False),
            'logit': (LogisticRegression(random_state=seed, C=0.5), True),
            'nb': (BernoulliNB(), True),
        }

    def fit(self, X: pd.DataFrame, y: Any) -> "ThreeLevelStack":
        x = X.reset_index(drop=True)
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        kf = StratifiedKFold(n_splits=self.n_folds, shuffle=True, random_state=2017 + self.random_state)
        folds = list(kf.split(x, y))
        xgb_params, xgb_lv3, lgb_params = self._params()
        seed = self.random_state
        self.lv1_ = {}
        lv1 = {}
        for name, (clf, scale) in self._sklearn().items():
            lv1[name], self.lv1_[name] = _sklearn_level(clf, x, y, folds, scale)
        lv1['xgb'], self.lv1_['xgb'] = _xgb_level(xgb_params, x, y, folds, use_rank=False)
        lv1['lgb'], self.lv1_['lgb'] = _lgb_level(lgb_params, x, y, folds, BIN_COLS, use_rank=False)
        lv1_train = pd.DataFrame(lv1)
        rf = RandomForestClassifier(n_estimators=200, n_jobs=N_JOBS, min_samples_split=5,
                                    max_depth=7, criterion='gini', random_state=seed)
        logit = LogisticRegression(random_state=seed, C=0.5)
        lv2: dict[str, np.ndarray] = {}
        self.lv2_: dict[str, Any] = {}
        lv2['rf_lf2'], self.lv2_['rf_lf2'] = _sklearn_level(rf, lv1_train, y, folds, True)
        lv2['logit_lv2'], self.lv2_['logit_lv2'] = _sklearn_level(logit, lv1_train, y, folds, True)
        lv2['xgb_lv2'], self.lv2_['xgb_lv2'] = _xgb_level(xgb_params, lv1_train, y, folds, True)
        lv2['lgb_lv2'], self.lv2_['lgb_lv2'] = _lgb_level(lgb_params, lv1_train, y, folds, [], True)
        lv2_train = pd.DataFrame(lv2)
        _, self.xgb_lv3_ = _xgb_level(xgb_lv3, lv2_train, y, folds, True)
        _, self.logit_lv3_ = _sklearn_level(logit, lv2_train, y, folds, True)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        x = X.reset_index(drop=True)
        lv1_test = pd.DataFrame({
            name: _booster_test(models, x, use_rank=False) if name in ('xgb', 'lgb')
            else _sklearn_test(models, x)
            for name, models in self.lv1_.items()
        })
        lv2_test = pd.DataFrame({
            'rf_lf2': _sklearn_test(self.lv2_['rf_lf2'], lv1_test),
            'logit_lv2': _sklearn_test(self.lv2_['logit_lv2'], lv1_test),
            'xgb_lv2': _booster_test(self.lv2_['xgb_lv2'], lv1_test, use_rank=True),
            'lgb_lv2': _booster_test(self.lv2_['lgb_lv2'], lv1_test, use_rank=True),
        })
        positive = (_sklearn_test(self.logit_lv3_, lv2_test) * 0.5
                    + _booster_test(self.xgb_lv3_, lv2_test, use_rank=True) * 0.5)
        return np.column_stack([1 - positive, positive])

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
    return Pipeline([("features", AuthorFeatures()), ("model", ThreeLevelStack())])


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
    probabilities = model.predict_proba(features.iloc[len(train):])[:, 1]
    metric = roc_auc_score(held[TARGET], probabilities)
    labels = kaggle.labels_at_share(probabilities, float(train[TARGET].mean()))
    return RunResult(float(metric), held.index.to_numpy(), labels)
