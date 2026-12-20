"""CES adapter: Kaggle kernel scirpus/loo-template-for-low-memory (E70, 05.11.2026).

bosch-production-line-performance: whether a part fails quality control. The kernel's
script re-expressed as a scikit-learn estimator chain; the script itself is not executed.
Line numbers are those of original/loo-template-for-low-memory.py.

  load     — the shared frame holds train_numeric only; the author also reads seven
             columns of train_categorical and five of train_date (l. 98–131). They are
             columns of the part's own row, so they are joined here once, by Id, and kept
             as frame columns. The model sees every listed column but Id and Response
             (l. 181), in the order the author's merges leave them: categorical, date,
             numeric, each in file order (read_csv's usecols keeps file order).
  halves   — the training rows by position: even rows ("visible", l. 160) only give the
             target means, odd rows ("blind", l. 161) are what the model is trained on.
  encode   — LeaveOneOut(..., useLOO=False) (l. 72–88, 163–170): each categorical and
             date column replaced by the mean Response of its value on the visible rows,
             through a left merge; values unseen there (and gaps) take the mean of the
             encoded column over the rows being encoded — the blind rows for training,
             the holdout's own rows for the holdout (l. 88).
  model    — xgb.train (l. 183–216): binary:logistic, eta 0.021, max_depth 7,
             colsample_bytree 0.82, min_child_weight 3, base_score 0.005, seed = fold
             number 0 (the run's model seed here), up to 50 rounds, stopping after 20
             rounds without a better MCC (the author's eval_mcc, maximised) on the blind
             training rows themselves (both watchlist entries are the training matrix);
             predictions from the first best_iteration + 1 trees (l. 217, 233).

Not carried over: the printed MCC and matthews_corrcoef on the training rows, feature
importance and its xgb.fmap file (l. 219–228, 238–244), the training-row predictions file
(l. 246–253) — none feeds the submission. The submission is the last file the author
writes, xgbsubmission1.csv: labels at probability > 0.08 (l. 259–263); to a probability
metric these are scored as the probabilities behind them, rawxgbsubmission1.csv (05.11 x),
and labelled at the class share (20.10/5) instead of at 0.08.

Behaviour on today's libraries (20.10/7), the same as the E71 check gives the original:
`feval` is xgboost's `custom_metric`, which with a built-in objective receives the same
transformed probabilities; `ntree_limit=limit` is `iteration_range=(0, limit)`; the merge
of l. 81–85 without `left_index=True`, which pandas now refuses beside `on=`; an encoded
column replaces the text column instead of being written into it with `.loc[:, col]`
(pandas 3 refuses floats in a str column); xgboost threads capped at CES_N_JOBS (the
author left the library default, all cores). See original-env/patches.md.

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
ROC AUC, predictions are labels at the training part's class share (20.10/5).
"""

import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline

from ces_runner import kaggle
from ces_runner.adapter import RunResult
from kaggle_frame import cli as frame_cli

NAME = "scirpus/loo-template-for-low-memory"
COMPETITION = "bosch-production-line-performance"
TASK = "binary"
TARGET = "Response"
METRIC = "roc_auc"
MSS_COLUMNS = ("L1_S24_F1316", "L1_S25_F2877", "L1_S24_F1255")  # 20.10/4
# The XGBoost settings live inside the wrapper; mpfi moves them by name (PPS).
MODEL_PARAMS = ("max_depth", "min_child_weight")
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))
# The author's lists (l. 106–121), in file order.
CATEGORICAL = ['L1_S24_F1510', 'L1_S24_F1525', 'L1_S24_F1559', 'L1_S24_F1582', 'L1_S24_F1827',
               'L3_S32_F3851', 'L3_S32_F3854']
DATE = ['L3_S30_D3496', 'L3_S30_D3501', 'L3_S30_D3506', 'L3_S30_D3511', 'L3_S30_D3516']
NUMERIC = ['L1_S24_F1604', 'L1_S24_F1632', 'L1_S24_F1695', 'L1_S24_F1723', 'L1_S24_F1846',
           'L3_S29_F3407', 'L3_S32_F3850', 'L3_S33_F3855', 'L3_S33_F3865', 'L3_S38_F3952']
FEATURES = CATEGORICAL + DATE + NUMERIC


def mcc(tp: float, tn: float, fp: float, fn: float) -> float:
    sup = tp * tn - fp * fn
    inf = (tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)
    if inf == 0:
        return 0
    else:
        return sup / np.sqrt(inf)


def eval_mcc(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """l. 19–49 without the show branch, which only feeds prints."""
    idx = np.argsort(y_prob)
    y_true_sort = y_true[idx]
    n = y_true.shape[0]
    nump = 1.0 * np.sum(y_true)
    numn = n - nump
    tp = nump
    tn = 0.0
    fp = numn
    fn = 0.0
    best_mcc = 0.0
    for i in range(n):
        if y_true_sort[i] == 1:
            tp -= 1.0
            fn += 1.0
        else:
            fp -= 1.0
            tn += 1.0
        new_mcc = mcc(tp, tn, fp, fn)
        if new_mcc >= best_mcc:
            best_mcc = new_mcc
    return best_mcc


def mcc_eval(y_prob: np.ndarray, dtrain: xgb.DMatrix) -> tuple[str, float]:
    return 'MCC', eval_mcc(dtrain.get_label(), y_prob)


class LeaveOneOutEncode(BaseEstimator, TransformerMixin):
    """l. 72–88 with useLOO=False: target means of the rows it is fitted on."""

    def __init__(self, columns: tuple[str, ...] = tuple(CATEGORICAL + DATE)) -> None:
        self.columns = columns

    def fit(self, X: pd.DataFrame, y: Any) -> "LeaveOneOutEncode":
        data = X[list(self.columns)].assign(Response=np.asarray(y))
        self.outcomes_ = {c: data.groupby(c)['Response'].mean().reset_index() for c in self.columns}
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = X.copy()
        for c in self.columns:
            x = pd.merge(X[[c]], self.outcomes_[c], how='left', on=c)['Response']
            out[c] = x.fillna(x.mean()).to_numpy()
        return out


class EarlyStoppedXGB(ClassifierMixin, BaseEstimator):
    """l. 183–233: early stopping on the author's MCC over the training matrix itself."""

    def __init__(self, random_state: int = 0, max_depth: int = 7, min_child_weight: int = 3) -> None:
        self.random_state = random_state
        self.max_depth = max_depth
        self.min_child_weight = min_child_weight

    def fit(self, X: pd.DataFrame, y: Any) -> "EarlyStoppedXGB":
        self.classes_ = np.unique(y)
        params = {'objective': "binary:logistic", 'eta': 0.021, 'max_depth': self.max_depth,
                  'colsample_bytree': 0.82, 'min_child_weight': self.min_child_weight,
                  'base_score': 0.005, 'nthread': N_JOBS, 'seed': self.random_state}
        dtrain = xgb.DMatrix(X, pd.Series(np.asarray(y)), silent=True)
        self.booster_ = xgb.train(params, dtrain, num_boost_round=50,
                                  evals=[(dtrain, 'train'), (dtrain, 'val')],
                                  early_stopping_rounds=20, custom_metric=mcc_eval,
                                  maximize=True, verbose_eval=False)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        limit = self.booster_.best_iteration + 1
        positive = self.booster_.predict(xgb.DMatrix(X, silent=True), iteration_range=(0, limit))
        return np.column_stack([1 - positive, positive])


def _columns_for(stem: str, columns: list[str], ids: pd.Series) -> pd.DataFrame:
    path = frame_cli.DATA_DIR / COMPETITION / "data" / f"{stem}.csv.zip"
    table = pd.read_csv(path, usecols=['Id', *columns], low_memory=False)
    return table[table['Id'].isin(set(ids))]


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    for stem, columns in (("train_categorical", CATEGORICAL), ("train_date", DATE)):
        side = _columns_for(stem, columns, frame['Id'])
        frame = frame.merge(side, on='Id', how='left', validate='one_to_one')
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    return Pipeline([("encode", LeaveOneOutEncode()), ("model", EarlyStoppedXGB())])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    train, held = frame.loc[~test], frame.loc[test]
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    encode, model = pipeline.steps[0][1], pipeline.steps[-1][1]
    X, y = train[FEATURES], train[TARGET].to_numpy()
    encode.fit(X.iloc[::2], y[::2])
    model.fit(encode.transform(X.iloc[1::2]), y[1::2])
    probabilities = model.predict_proba(encode.transform(held[FEATURES]))[:, 1]
    metric = roc_auc_score(held[TARGET], probabilities)
    labels = kaggle.labels_at_share(probabilities, float(train[TARGET].mean()))
    return RunResult(float(metric), held.index.to_numpy(), labels)
