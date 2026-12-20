"""CES adapter: Kaggle kernel engenious/generic-workflow-for-binary-probability (E70, 01.11.2026).

bnp-paribas-cardif-claims-management: whether a claim can be accelerated. The kernel's
script re-expressed as a scikit-learn Pipeline; the script itself is not executed. Line
numbers are those of generic-workflow-for-binary-probability.py.

  features — the author's feature code, kept as written (l. 20–60): a count of gaps per
             row; ID dropped; for every column (null_count included) a 0/1 column
             "<col>_nan_"; all gaps filled with -9999; every text column coded
             1000, 1005, ... in order of first appearance ("<col>_vect_") and, if it has
             fewer than 150 distinct values, one-hot columns "<col>_<value>" appended
             after all others; the text columns dropped. Like the author's train/test
             concatenation (l. 26), it runs on every row at once: the training part
             first, the holdout after.
  model    — the mean of three regressors on the 0/1 target, each prediction clipped
             to [0, 1] (l. 103–110), in the author's order (l. 76): ExtraTreesRegressor and
             RandomForestRegressor (150 trees, max_depth 6, max_features 80,
             min_samples_split 4, min_samples_leaf 2), fitted on every training row, and
             XGBRegressor (150 rounds, depth 6, eta 0.02, subsample 0.9, colsample_bytree
             0.85, squared error) fitted on 65 % of the training rows with early stopping
             after 20 rounds on log loss of the other 35 % (train_test_split, l. 92–93; models l. 69–72).

One seed, g['rs'] = 2016 (l. 67), seeds all three models and the 65/35 split; here the
run's model seed takes its place everywhere (`random_state` of the blend and of each model).
The forests are wrapped in GridSearchCV with an empty grid and cv=2 (l. 82–83): that only
scores two folds and refits the same estimator on all rows, so the refit is what is carried
over. Threads: CES_N_JOBS (the author's n_jobs=-1; results do not depend on it).

Behaviour on today's libraries (20.10/7), the same as the E71 check gives the original:
text columns are object columns, as pandas read them in 2016 (the author's dtype ==
'object' test and the -9999 fill depend on it); objective reg:linear is reg:squarederror
under its current name; xgboost takes early stopping and the metric on the estimator and
predicts with the best iteration.

Not carried over: the cross-validation scores and in-sample log losses that are only
printed (l. 62–65, 84–100), the spread table and results_analysis.csv (l. 111–116), the
submission file (l. 117–119); random.seed(2016) (l. 10) seeds nothing the script uses; the
classifiers etc, rfc and xgc (l. 68, 70, 73) are built but left out of clf by the author (l. 76).

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
ROC AUC, predictions are labels at the training part's class share (20.10/5).
"""

import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin, clone
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "engenious/generic-workflow-for-binary-probability"
COMPETITION = "bnp-paribas-cardif-claims-management"
TASK = "binary"
TARGET = "target"
METRIC = "roc_auc"
MSS_COLUMNS = ("v22", "v50", "v56")  # 20.10/4
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))
SEED = 2016


class AuthorFeatures(BaseEstimator, TransformerMixin):
    """Lines 20–60 over every row given."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorFeatures":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df_all = X.astype({c: object for c in X.columns if pd.api.types.is_string_dtype(X[c])})
        df_all = df_all.reset_index(drop=True)
        df_all['null_count'] = df_all.isnull().sum(axis=1).tolist()
        df_all_temp = df_all['ID']
        df_all = df_all.drop(['ID'], axis=1)
        df_data_types = df_all.dtypes[:]
        d_col_drops = []
        # Columns are collected and joined at once (the author adds them one by one); same order.
        nan_cols = df_all.isnull().astype(float).add_suffix('_nan_')
        df_all = pd.concat([df_all, nan_cols], axis=1).fillna(-9999)
        vect_cols = {}
        for col, dtype in df_data_types.items():
            if str(dtype) == 'object':
                df_u = pd.unique(df_all[col].to_numpy().ravel())
                d = {str(s): 1000 + 5 * j for j, s in enumerate(df_u)}
                vect_cols[str(col) + '_vect_'] = df_all[col].map(lambda x, d=d: d[str(x)])
                d_col_drops.append(str(col))
                if len(df_u) < 150:
                    dummies = pd.get_dummies(df_all[col]).rename(columns=lambda x, col=col: str(col) + '_' + str(x))
                    df_all_temp = pd.concat([df_all_temp, dummies], axis=1)
        df_all = pd.concat([df_all, pd.DataFrame(vect_cols)], axis=1)
        df_all_temp = df_all_temp.drop(['ID'], axis=1)
        df_all = pd.concat([df_all, df_all_temp], axis=1)
        return df_all.drop(d_col_drops, axis=1)


class ClippedMean(ClassifierMixin, BaseEstimator):
    """Lines 76–110: the mean of the three regressors' predictions, each clipped to [0, 1]."""

    def __init__(self, etr: Any = None, rfr: Any = None, xgr: Any = None,
                 eval_share: float = 0.35, random_state: int = SEED) -> None:
        self.etr = etr
        self.rfr = rfr
        self.xgr = xgr
        self.eval_share = eval_share
        self.random_state = random_state

    def _models(self) -> list[tuple[str, Any]]:
        return [(n, m) for n, m in (("etr", self.etr), ("rfr", self.rfr), ("xgr", self.xgr)) if m is not None]

    def fit(self, X: pd.DataFrame, y: Any) -> "ClippedMean":
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        self.fitted_ = []
        for name, model in self._models():
            model = clone(model)
            if name[:1] != "x":
                model.fit(X, y)
            else:
                X_fit, X_eval, y_fit, y_eval = train_test_split(
                    X, y, test_size=self.eval_share, train_size=1 - self.eval_share,
                    random_state=self.random_state)
                model.fit(X_fit, y_fit, eval_set=[(X_eval, y_eval)], verbose=0)
            self.fitted_.append(model)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        clipped = [np.clip(np.asarray(m.predict(X), dtype=float), 0.0, 1.0) for m in self.fitted_]
        positive = np.average(np.column_stack(clipped), axis=1)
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
    g = {'ne': 150, 'md': 6, 'mf': 80, 'rs': SEED}
    etr = ExtraTreesRegressor(n_estimators=g['ne'], max_depth=g['md'], max_features=g['mf'], random_state=g['rs'],
                              min_samples_split=4, min_samples_leaf=2, verbose=0, n_jobs=N_JOBS)
    rfr = RandomForestRegressor(n_estimators=g['ne'], max_depth=g['md'], max_features=g['mf'], random_state=g['rs'],
                                min_samples_split=4, min_samples_leaf=2, verbose=0, n_jobs=N_JOBS)
    xgr = xgb.XGBRegressor(n_estimators=g['ne'], max_depth=g['md'], random_state=g['rs'], missing=np.nan,
                           learning_rate=0.02, subsample=0.9, colsample_bytree=0.85, objective='reg:squarederror',
                           early_stopping_rounds=20, eval_metric="logloss", n_jobs=N_JOBS)
    return Pipeline([("features", AuthorFeatures()), ("model", ClippedMean(etr, rfr, xgr))])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    train, held = frame.loc[~test], frame.loc[test]
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    prepare, model = pipeline[:-1], pipeline.steps[-1][1]
    features = prepare.fit_transform(pd.concat([train, held]).drop(columns=[TARGET]))
    model.fit(features.iloc[:len(train)], train[TARGET].to_numpy())
    probabilities = model.predict_proba(features.iloc[len(train):])[:, 1]
    metric = roc_auc_score(held[TARGET], probabilities)
    labels = kaggle.labels_at_share(probabilities, float(train[TARGET].mean()))
    return RunResult(float(metric), held.index.to_numpy(), labels)
