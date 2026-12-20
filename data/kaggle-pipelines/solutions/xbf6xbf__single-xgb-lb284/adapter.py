"""CES adapter: Kaggle kernel xbf6xbf/single-xgb-lb284 (E70 rules, transfer of 05.11.2026).

porto-seguro-safe-driver-prediction: whether a driver files a claim, scored by the
normalized Gini. The script's model re-expressed as a scikit-learn Pipeline; the script is
not executed. Line numbers are those of original/single-xgb-lb284.py.

  rows     — line 24 drops the row labelled 149161 from the training table the author
             reads (row 149161 of the full Kaggle train, id 372820). Our training part has
             80 000 rows and no such label, so on the author's own line pandas raises
             KeyError; the same minimal patch as in the original (02.11 e, patches.md):
             the row is dropped only where the training part has it. Kaggle id 372820 is
             not in the competition frame, so nothing is dropped here either way.
  features — `AuthorFeatures`, lines 21–148: -1 read as missing (line 23, na_values=-1,
             per part, as read_csv does per file); the ps_calc_* columns and
             ps_ind_10_bin…ps_ind_13_bin dropped (lines 137–138); `negative_one_vals`,
             the row's count of missing values min-max scaled, fitted on each part apart
             (lines 101–103, 144–146: the holdout is scaled with its own min and max);
             float64 → float32, int64 → int8 (lines 93–98); one-hot of every *_cat column
             over the training part and the holdout together, dummies seen fewer than 50
             times in both together dropped (lines 106–125, 148). As in the author's
             train/test concatenation it is fitted on every row at once: the training
             part first, the holdout after (`first_part` rows).
  model    — `FoldXGB`, lines 41–73 and 128–179: five xgboost boosters, one per fold of
             StratifiedKFold(5, shuffle=True, random_state=2017), binary:logistic, eta
             0.04, max_depth 5, min_child_weight 9.15, gamma 0.59, subsample 0.8,
             colsample_bytree 0.8, alpha 10.4, lambda 5, 431 rounds; each predicts the
             holdout and the five probabilities are summed after division by 5
             (do_logit=False, line 178). The fold seed 2017 stays fixed; the booster
             seed 2017 is the run's model seed.

Not transferred: the input listing (line 12), the out-of-fold predictions of the training
rows and their file (lines 66, 70, 181–187: written for a stacker, they do not reach the
submission), prints.

Behaviour on today's libraries (20.10/7), the same as the E71 check gives the original:
`predict(..., ntree_limit=431)` → `iteration_range=(0, 431)` (xgboost 3.4.1 has no
ntree_limit; the boosters have exactly 431 rounds); `nthread` is CES_N_JOBS (the author's 5
capped to 4 in the original). get_dummies now yields bool columns, so `.values` of a frame
of float32, int8 and bool is an object matrix, which xgboost takes as the same numbers;
kept as the author's line gives it, in both.

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric the
normalized Gini of the probabilities, predictions are labels at the training part's class
share (20.10/5).
"""

import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "xbf6xbf/single-xgb-lb284"
COMPETITION = "porto-seguro-safe-driver-prediction"
TASK = "binary"
TARGET = "target"
METRIC = "normalized_gini"
MSS_COLUMNS = ("ps_car_11_cat", "ps_calc_02", "ps_car_12")  # 20.10/4
# The booster settings live inside the fold wrapper; mpfi moves them by name (PPS).
MODEL_PARAMS = ("max_depth", "num_boost_round")
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))
DROPPED_ROW = 149161
IND_DROP = ['ps_ind_10_bin', 'ps_ind_11_bin', 'ps_ind_12_bin', 'ps_ind_13_bin']
OHE_THRESHOLD = 50
PARAMS = {
    'objective': 'binary:logistic',
    'eval_metric': 'logloss',
    'eta': 0.04,
    'min_child_weight': 9.15,
    'gamma': 0.59,
    'subsample': 0.8,
    'colsample_bytree': 0.8,
    'alpha': 10.4,
    'lambda': 5,
}


def _read_as_author(part: pd.DataFrame) -> pd.DataFrame:
    """na_values=-1 of line 23: a column turns float only where its part holds a -1."""
    part = part.copy()
    for col in part.columns:
        if (part[col] == -1).any():
            part[col] = part[col].replace(-1, np.nan)
    return part


def _drop_columns(df: pd.DataFrame, col_names: Any) -> pd.DataFrame:
    return df.drop(col_names, axis=1)


def _dtype_transform(df: pd.DataFrame) -> pd.DataFrame:
    for col in df.select_dtypes(include=['float64']).columns:
        df[col] = df[col].astype(np.float32)
    for col in df.select_dtypes(include=['int64']).columns:
        df[col] = df[col].astype(np.int8)
    return df


def _negative_one_vals(df: pd.DataFrame) -> pd.DataFrame:
    df['negative_one_vals'] = MinMaxScaler().fit_transform(df.isnull().sum(axis=1).values.reshape(-1, 1))
    return df


def _transform_one(df: pd.DataFrame) -> pd.DataFrame:
    df = _drop_columns(df, df.columns[df.columns.str.startswith('ps_calc_')])
    df = _drop_columns(df, IND_DROP)
    df = _negative_one_vals(df)
    return _dtype_transform(df)


def _ohe(df_train: pd.DataFrame, df_test: pd.DataFrame, cat_features: list[str],
         threshold: int = OHE_THRESHOLD) -> tuple[pd.DataFrame, pd.DataFrame]:
    combine = pd.concat([df_train, df_test], axis=0)
    for column in cat_features:
        temp = pd.get_dummies(pd.Series(combine[column]), prefix=column)
        _abort_cols = [c for c in temp.columns if temp[c].sum() < threshold]
        _remain_cols = [c for c in temp.columns if c not in _abort_cols]
        combine = pd.concat([combine, temp[_remain_cols]], axis=1)
        combine = combine.drop([column], axis=1)
    return combine[:df_train.shape[0]], combine[df_train.shape[0]:]


class AuthorFeatures(BaseEstimator, TransformerMixin):
    """Lines 21–148 over every row: the training part first, the holdout after."""

    def __init__(self, first_part: int = 0) -> None:
        self.first_part = first_part

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorFeatures":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.drop(columns=['id', TARGET], errors='ignore').reset_index(drop=True)
        cut = self.first_part or len(X)
        df_train = _transform_one(_read_as_author(X.iloc[:cut]))
        df_test = _transform_one(_read_as_author(X.iloc[cut:]))
        cats = [a for a in df_train.columns if a.endswith('cat')]
        df_train, df_test = _ohe(df_train, df_test, cats)
        return pd.concat([df_train, df_test], axis=0)


class FoldXGB(ClassifierMixin, BaseEstimator):
    """SingleXGB.oof of lines 41–73: one booster per fold, their test probabilities averaged."""

    def __init__(self, n_folds: int = 5, fold_seed: int = 2017, num_boost_round: int = 431,
                 max_depth: int = 5, random_state: int = 0) -> None:
        self.n_folds = n_folds
        self.fold_seed = fold_seed
        self.num_boost_round = num_boost_round
        self.max_depth = max_depth
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y: Any) -> "FoldXGB":
        X_values, y_values = X.values, np.asarray(y)
        self.classes_ = np.unique(y_values)
        params = {**PARAMS, 'max_depth': self.max_depth, 'seed': self.random_state,
                  'nthread': N_JOBS, 'verbosity': 0}
        skf = StratifiedKFold(n_splits=self.n_folds, shuffle=True, random_state=self.fold_seed)
        self.boosters_ = []
        for trn_idx, _ in skf.split(X_values, y_values):
            dtrn = xgb.DMatrix(data=X_values[trn_idx], label=y_values[trn_idx])
            self.boosters_.append(xgb.train(params=params, dtrain=dtrn,
                                            num_boost_round=self.num_boost_round))
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        dtest = xgb.DMatrix(data=X.values)
        positive = np.zeros(len(X), dtype=np.float64)
        for booster in self.boosters_:
            prob = booster.predict(dtest, iteration_range=(0, self.num_boost_round))
            positive += prob / self.n_folds
        return np.column_stack([1 - positive, positive])

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.classes_[(self.predict_proba(X)[:, 1] >= 0.5).astype(int)]


def _gini(y: np.ndarray, p: np.ndarray) -> float:
    rows = np.asarray(np.c_[y, p, np.arange(len(y))], dtype=float)
    rows = rows[np.lexsort((rows[:, 2], -rows[:, 1]))]
    return float((rows[:, 0].cumsum().sum() / rows[:, 0].sum() - (len(y) + 1) / 2) / len(y))


def normalized_gini(y: np.ndarray, p: np.ndarray) -> float:
    return _gini(y, p) / _gini(y, y)


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    return Pipeline([("features", AuthorFeatures()), ("model", FoldXGB())])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    train, held = frame.loc[~test], frame.loc[test]
    share = float(train[TARGET].mean())
    if len(train) > DROPPED_ROW:
        train = train.drop(train.index[DROPPED_ROW])
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    if "features" in pipeline.named_steps:
        pipeline.set_params(features__first_part=len(train))
    prepare, model = pipeline[:-1], pipeline.steps[-1][1]
    features = prepare.fit_transform(pd.concat([train, held]).drop(columns=[TARGET]))
    model.fit(features.iloc[:len(train)], train[TARGET].to_numpy())
    probabilities = model.predict_proba(features.iloc[len(train):])[:, 1]
    metric = normalized_gini(held[TARGET].to_numpy(), probabilities)
    labels = kaggle.labels_at_share(probabilities, share)
    return RunResult(float(metric), held.index.to_numpy(), labels)
