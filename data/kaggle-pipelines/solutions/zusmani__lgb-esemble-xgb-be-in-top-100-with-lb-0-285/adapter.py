"""CES adapter: Kaggle kernel zusmani/lgb-esemble-xgb-be-in-top-100-with-lb-0-285 (E70, 06.11.2026).

porto-seguro-safe-driver-prediction: whether a driver files a claim. The script's final
submission (a blend of an XGBoost model and a stack of four LightGBM models) re-expressed
as a scikit-learn Pipeline; the script is not executed. Line numbers are those of
original/lgb-esemble-xgb-be-in-top-100-with-lb-0-285.py.

  missing  — -1 replaced by NaN in every row, training part and holdout (lines 22–23).
  model    — everything the author fits, on the training part only:
    prepare  medians and means of the training columns after that replacement (27–28),
             training gaps filled back with -1 (29; the holdout keeps NaN, as the author's
             test does), the distinct training values of every column (30).
    xgb      a quarter of the training rows split off with the author's random_state 99
             (47) for early stopping; transform_df (49–66: ps_car_13 x ps_reg_03, the
             count of -1 per row, above-median and above-mean flags of every non-binary
             column, one-hot columns of columns with 3–6 distinct training values) on both
             pieces and on the holdout (78–81; the author maps it over a Pool of row chunks,
             a row-wise map, so it is applied whole here); rows whose non-ps_calc features
             repeat in the training part dropped (87–93); ps_calc columns not used (84);
             xgb.train with the author's parameters (46: eta 0.02, depth 4, subsample and
             colsample_bytree 0.9, binary:logistic, seed 99), up to 5000 rounds, stopping
             after 200 on the author's gini of the split-off quarter (37–44, 101–102);
             prediction with 45 trees beyond the best (103), then exp(p) − 1 clipped to
             [0, 1] (104) and rounded to 5 decimals as the author's xgb_submission.csv
             stores it (105, 226).
    stack    the training part with -1 gaps, id, target and ps_calc columns dropped (112–117)
             and the holdout with NaN gaps; Ensemble.fit_predict (120–160): StratifiedKFold
             3 folds, shuffle, random_state 2016; four LGBMClassifier (163–209) fitted per
             fold, out-of-fold scores train a LogisticRegression, the holdout scores of a
             model averaged over its three folds; the stacker's probability round-tripped
             through CSV as the author's lgb_esm_submission.csv (219–225).
    blend    0.07 · stack + 0.03 · xgb, then exp(x) − 1 clipped to [0, 1] (225–234).

Seeds (offset mapping, author's seed + s): run seed s gives xgboost seed 99 + s, the first
three LightGBM random_state 99 + s; the fourth LightGBM, which the author leaves unseeded,
gets LightGBM's default subseeds + s (data_random_seed 1 + s, feature_fraction_seed 2 + s,
bagging_seed 3 + s, drop_seed 4 + s, objective_seed 5 + s, extra_seed 6 + s). Seed 0 is
the author's run. The split seed 99 (47) and the fold seed 2016 (131) are the author's and
stay fixed.

LightGBM runs with deterministic=True and force_row_wise=True (not the author's): without
them two runs of one seed differ by up to 3e-6 in the stack's score on a 10k-row slice
(measured; force_row_wise alone did not remove it); the docs pair the two for stable results.

Not transferred: the stacker's printed cross_val_score (155–156; printed only, feeds
nothing), the training-set evaluation printout of xgb.train, the written files.

Behaviour on today's libraries (20.10/7), the same as the E71 check gives the original:
np.int → int; best_ntree_limit + 45 → iteration_range (0, best_iteration + 1 + 45).

Evaluation (20.10/2, 20.10/5): the competition's shared holdout (`ces_runner.kaggle`),
normalized Gini of the blended scores; predictions are labels at the training part's
class share.
"""

import io
import os
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn import metrics
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin, clone
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "zusmani/lgb-esemble-xgb-be-in-top-100-with-lb-0-285"
COMPETITION = "porto-seguro-safe-driver-prediction"
TASK = "binary"
TARGET = "target"
KEY = "id"
METRIC = "normalized_gini"
MSS_COLUMNS = ("ps_car_11_cat", "ps_calc_02", "ps_car_12")  # 20.10/4
# The boosters are built inside the wrapper; mpfi moves these by name (PPS).
MODEL_PARAMS = ("max_depth", "min_child_samples")
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))

XGB_PARAMS = {'eta': 0.02, 'subsample': 0.9, 'colsample_bytree': 0.9,
              'objective': 'binary:logistic', 'eval_metric': 'auc', 'silent': True}
LGB_PARAMS = [
    {'learning_rate': 0.02, 'n_estimators': 650, 'max_bin': 10, 'subsample': 0.8,
     'subsample_freq': 10, 'colsample_bytree': 0.8},
    {'n_estimators': 1090, 'learning_rate': 0.02, 'colsample_bytree': 0.3, 'subsample': 0.7,
     'subsample_freq': 2, 'num_leaves': 16},
    {'n_estimators': 1100, 'max_depth': 4, 'learning_rate': 0.02},
    {'n_estimators': 1450, 'max_bin': 20, 'max_depth': 6, 'learning_rate': 0.25,
     'boosting_type': 'gbdt', 'objective': 'binary', 'min_data': 500, 'min_hessian': 0.05,
     'verbose': 0},
]
LGB_DEFAULT_SUBSEEDS = {'data_random_seed': 1, 'feature_fraction_seed': 2, 'bagging_seed': 3,
                        'drop_seed': 4, 'objective_seed': 5, 'extra_seed': 6}
AUTHOR_SEED = 99


def _gini(y: Any, pred: Any) -> float:
    fpr, tpr, thr = metrics.roc_curve(y, pred, pos_label=1)
    return float(2 * metrics.auc(fpr, tpr) - 1)


def _gini_xgb(pred: Any, y: Any) -> tuple[str, float]:
    return 'gini', _gini(y.get_label(), pred)


def _transform_df(df: pd.DataFrame, d_median: pd.Series, d_mean: pd.Series,
                  one_hot: dict[str, list[Any]]) -> pd.DataFrame:
    df = pd.DataFrame(df)
    dcol = [c for c in df.columns if c not in ['id', 'target']]
    df['ps_car_13_x_ps_reg_03'] = df['ps_car_13'] * df['ps_reg_03']
    df['negative_one_vals'] = np.sum((df[dcol] == -1).values, axis=1)
    for c in dcol:
        if '_bin' not in c:
            df[c + str('_median_range')] = (df[c].values > d_median[c]).astype(int)
            df[c + str('_mean_range')] = (df[c].values > d_mean[c]).astype(int)
    for c in one_hot:
        if len(one_hot[c]) > 2 and len(one_hot[c]) < 7:
            for val in one_hot[c]:
                df[c + '_oh_' + str(val)] = (df[c].values == val).astype(int)
    return df.reset_index(drop=True)


def _csv_round_trip(values: np.ndarray, float_format: str | None) -> np.ndarray:
    """The author writes each submission to CSV and reads it back before blending (105, 222, 225–226)."""
    buffer = io.StringIO()
    pd.DataFrame({'target': values}).to_csv(buffer, index=False, float_format=float_format)
    buffer.seek(0)
    return pd.read_csv(buffer)['target'].to_numpy()


class MissingAsNaN(BaseEstimator, TransformerMixin):
    """Lines 22–23: the competition's -1 gaps as NaN, in every row."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "MissingAsNaN":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return X.replace(-1, np.nan)


class XgbLgbBlend(ClassifierMixin, BaseEstimator):
    """Lines 27–234: the XGBoost model and the LightGBM stack, blended 0.03 / 0.07."""

    def __init__(self, random_state: int = 0, max_depth: int = 4,
                 min_child_samples: int = 500) -> None:
        self.random_state = random_state
        self.max_depth = max_depth
        self.min_child_samples = min_child_samples

    def _lgb_models(self) -> list[lgb.LGBMClassifier]:
        seed = AUTHOR_SEED + self.random_state
        params = [dict(p) for p in LGB_PARAMS]
        params[0]['min_child_samples'] = self.min_child_samples
        for p in params[:3]:
            p['random_state'] = seed
        params[3].update({k: v + self.random_state for k, v in LGB_DEFAULT_SUBSEEDS.items()})
        # Without these two runs of one seed differ in the sixth digit (multithreaded sums).
        return [lgb.LGBMClassifier(**p, n_jobs=N_JOBS, deterministic=True, force_row_wise=True)
                for p in params]

    def fit(self, X: pd.DataFrame, y: Any) -> "XgbLgbBlend":
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        train = X.reset_index(drop=True).copy()
        train.insert(1, TARGET, y)
        self.d_median_ = train.median(axis=0)
        self.d_mean_ = train.mean(axis=0)
        train = train.fillna(-1)
        self.one_hot_ = {c: list(train[c].unique()) for c in train.columns if c not in ['id', 'target']}

        x1, x2, _, _ = train_test_split(train, train['target'], test_size=0.25, random_state=99)
        x1, x2 = self._transform(x1), self._transform(x2)
        col = [c for c in x1.columns if c not in ['id', 'target']]
        self.col_ = [c for c in col if not c.startswith('ps_calc_')]
        tdups = self._transform(train)
        dups = tdups[tdups.duplicated(subset=self.col_, keep=False)]
        x1 = x1[~(x1['id'].isin(dups['id'].values))]
        x2 = x2[~(x2['id'].isin(dups['id'].values))]
        y1, y2 = x1['target'], x2['target']
        x1, x2 = x1[self.col_], x2[self.col_]
        params = {**XGB_PARAMS, 'max_depth': self.max_depth,
                  'seed': AUTHOR_SEED + self.random_state, 'nthread': N_JOBS}
        watchlist = [(xgb.DMatrix(x1, y1), 'train'), (xgb.DMatrix(x2, y2), 'valid')]
        self.xgb_ = xgb.train(params, xgb.DMatrix(x1, y1), 5000, watchlist, custom_metric=_gini_xgb,
                              maximize=True, verbose_eval=False, early_stopping_rounds=200)

        lgb_train = train.drop(['target', 'id'], axis=1)
        self.lgb_cols_ = [c for c in lgb_train.columns if not c.startswith('ps_calc_')]
        X_fit = np.array(lgb_train[self.lgb_cols_])
        folds = list(StratifiedKFold(n_splits=3, shuffle=True, random_state=2016).split(X_fit, y))
        models = self._lgb_models()
        S_train = np.zeros((X_fit.shape[0], len(models)))
        # The author refits one estimator per fold and predicts the test at once; the
        # holdout comes later here, so each fold keeps its own fitted copy.
        self.folds_: list[list[lgb.LGBMClassifier]] = []
        for i, model in enumerate(models):
            fitted = []
            for train_idx, test_idx in folds:
                clf = clone(model).fit(X_fit[train_idx], y[train_idx])
                S_train[test_idx, i] = clf.predict_proba(X_fit[test_idx])[:, 1]
                fitted.append(clf)
            self.folds_.append(fitted)
        self.stacker_ = LogisticRegression().fit(S_train, y)
        return self

    def _transform(self, df: pd.DataFrame) -> pd.DataFrame:
        return _transform_df(df, self.d_median_, self.d_mean_, self.one_hot_)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        test = X.reset_index(drop=True)
        xgb_test = self._transform(test)
        best = self.xgb_.best_iteration + 1 + 45
        p_xgb = self.xgb_.predict(xgb.DMatrix(xgb_test[self.col_]), iteration_range=(0, best))
        p_xgb = (np.exp(p_xgb) - 1.0).clip(0, 1)
        p_xgb = _csv_round_trip(p_xgb, '%.5f')

        T = np.array(test.drop(['id'], axis=1)[self.lgb_cols_])
        S_test = np.zeros((T.shape[0], len(self.folds_)))
        for i, fitted in enumerate(self.folds_):
            S_test_i = np.zeros((T.shape[0], len(fitted)))
            for j, clf in enumerate(fitted):
                S_test_i[:, j] = clf.predict_proba(T)[:, 1]
            S_test[:, i] = S_test_i.mean(axis=1)
        p_lgb = _csv_round_trip(self.stacker_.predict_proba(S_test)[:, 1], None)

        blend = (p_lgb * 0.07) + (p_xgb * 0.03)
        positive = (np.exp(blend) - 1.0).clip(0, 1)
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
    return Pipeline([("missing", MissingAsNaN()), ("model", XgbLgbBlend())])


def normalized_gini(y: np.ndarray, p: np.ndarray) -> float:
    def gini(a: np.ndarray, b: np.ndarray) -> float:
        rows = np.asarray(np.c_[a, b, np.arange(len(a))], dtype=float)
        rows = rows[np.lexsort((rows[:, 2], -rows[:, 1]))]
        return float((rows[:, 0].cumsum().sum() / rows[:, 0].sum() - (len(a) + 1) / 2) / len(a))
    return gini(y, p) / gini(y, y)


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    features = frame.drop(columns=[TARGET])
    pipeline.fit(features.loc[~test], frame.loc[~test, TARGET])
    scores = pipeline.predict_proba(features.loc[test])[:, 1]
    metric = normalized_gini(frame.loc[test, TARGET].to_numpy(), scores)
    labels = kaggle.labels_at_share(scores, float(frame.loc[~test, TARGET].mean()))
    return RunResult(float(metric), frame.index[test].to_numpy(), labels)
