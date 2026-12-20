"""CES adapter: Kaggle kernel zhugds/scirpus-extreme-bayes-faron-36312 (E70, 04.11.2026).

bosch-production-line-performance: whether a part fails quality control. The kernel's
script re-expressed as a scikit-learn Pipeline; the script itself is not executed. Line
numbers are those of scirpus-extreme-bayes-faron-36312.py.

  load     — the shared frame holds train_numeric only; the author also reads seven
             columns of train_categorical and five of train_date (l. 184–214), and a
             mindate per part: the earliest of its date columns, taking one column per
             station in file order and every column of stations 24 and 25 (l. 9–83).
             Both depend on the part's own row alone, so they are read once for the
             frame's Ids and kept as frame columns.
  features — over the training and test rows together (l. 86–95): sorted by mindate and
             Id (parts without a date last), mindate_id_diff the difference of Id to the
             previous part in that order, mindate_id_diff_reverse minus the difference to
             the next one; joined back by Id (l. 259–260).
  model    — the training rows in their order split into even ("visible") and odd
             ("blind") positions (l. 263–264); the twelve categorical and date columns of
             the blind half and of the test rows replaced by the mean target of their
             value on the visible half, values the visible half lacks (and gaps) filled
             with the mean of the encoded column over the rows being encoded, the test
             rows by their own mean (LeaveOneOut with useLOO=False, l. 165–181, 266–273).
             xgb.train on the blind half only (binary:logistic, eta 0.0125, max_depth 8,
             subsample and colsample_bytree 0.9, min_child_weight 5, base_score 0.005,
             seed 6666, up to 95 rounds), stopping after 20 rounds without a better MCC on
             the blind half itself (the author's watchlist names it twice, l. 311–322);
             the test is scored with the trees up to the best round (l. 323–341).
             Features in the author's column order: categorical, date and numeric columns
             each in file order, duplicates of the author's list read once, then mindate
             and the two differences (l. 284–286).

Not carried over: the MCC and feature importance printouts (l. 328–349), the training
predictions file (l. 351–357) and the hard-label submission at the threshold
1 − best_proba (l. 359–370): the probabilities the author writes to rawxgbsubmission1.csv
are what the adapter returns, the decision is taken at the class share (20.10/5).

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

NAME = "zhugds/scirpus-extreme-bayes-faron-36312"
COMPETITION = "bosch-production-line-performance"
TASK = "binary"
TARGET = "Response"
METRIC = "roc_auc"
MSS_COLUMNS = ("L1_S24_F1316", "L1_S25_F2877", "L1_S24_F1255")  # 20.10/4
# The XGBoost settings live inside the wrapper; mpfi moves them by name (PPS).
MODEL_PARAMS = ("max_depth", "min_child_weight")
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))
CHUNKSIZE = 50000
CATEGORICAL = ['L1_S24_F1510', 'L1_S24_F1525', 'L1_S24_F1559', 'L1_S24_F1582', 'L1_S24_F1827',
               'L3_S32_F3851', 'L3_S32_F3854']
DATES = ['L3_S30_D3496', 'L3_S30_D3501', 'L3_S30_D3506', 'L3_S30_D3511', 'L3_S30_D3516']
NUMERIC = ['L1_S24_F867', 'L1_S24_F1498', 'L1_S24_F1604', 'L1_S24_F1609', 'L1_S24_F1632',
           'L1_S24_F1695', 'L1_S24_F1723', 'L1_S24_F1846', 'L2_S26_F3117', 'L3_S29_F3407',
           'L3_S30_F3609', 'L3_S32_F3850', 'L3_S33_F3855', 'L3_S33_F3865', 'L3_S33_F3871',
           'L3_S38_F3952', 'L3_S38_F3956', 'L3_S38_F3960']
MINDATE = ['mindate', 'mindate_id_diff', 'mindate_id_diff_reverse']
ENCODED = CATEGORICAL + DATES
FEATURES = CATEGORICAL + DATES + NUMERIC + MINDATE


def useful_date_features(columns: list[str]) -> list[str]:
    """Lines 11–37: Id, every column of stations 24 and 25, the first of every other station."""
    seen = np.zeros(52)
    rv = []
    for f in columns:
        if f == 'Id' or 'S24' in f or 'S25' in f:
            rv.append(f)
            continue
        station = int(f.split('_')[1][1:])
        if seen[station]:
            continue
        seen[station] = 1
        rv.append(f)
    return rv


class MindateFeatures(BaseEstimator, TransformerMixin):
    """Lines 86–95 over every row at once."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "MindateFeatures":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df_mindate = X[['Id', 'mindate']].copy()
        df_mindate.sort_values(by=['mindate', 'Id'], inplace=True)
        df_mindate['mindate_id_diff'] = df_mindate.Id.diff()
        midr = np.full_like(df_mindate.mindate_id_diff.values, np.nan)
        midr[0:-1] = -df_mindate.mindate_id_diff.values[1:]
        df_mindate['mindate_id_diff_reverse'] = midr
        out = X.copy()
        out[['mindate_id_diff', 'mindate_id_diff_reverse']] = (
            df_mindate[['mindate_id_diff', 'mindate_id_diff_reverse']].loc[X.index]
        )
        return out


def leave_one_out(data1: pd.DataFrame, y1: np.ndarray, data2: pd.DataFrame, column: str) -> np.ndarray:
    """Lines 165–181 with useLOO=False: the mean target of data1 per value, data2's own mean for the rest."""
    grp = pd.DataFrame({column: data1[column].to_numpy(), 'Response': y1})
    grpOutcomes = grp.groupby(column)['Response'].mean().reset_index()
    x = pd.merge(data2[[column]], grpOutcomes, how='left', on=column)['Response']
    return x.fillna(x.mean()).to_numpy()


def mcc(tp: float, tn: float, fp: float, fn: float) -> float:
    sup = tp * tn - fp * fn
    inf = (tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)
    if inf == 0:
        return 0
    else:
        return sup / np.sqrt(inf)


def eval_mcc(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Lines 106–142: the best MCC over thresholds, as the author computes it."""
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
    prev_proba = -1
    for i in range(n):
        proba = y_prob[idx[i]]
        if proba != prev_proba:
            prev_proba = proba
            new_mcc = mcc(tp, tn, fp, fn)
            if new_mcc >= best_mcc:
                best_mcc = new_mcc
        if y_true_sort[i] == 1:
            tp -= 1.0
            fn += 1.0
        else:
            fp -= 1.0
            tn += 1.0
    return best_mcc


def mcc_eval(y_prob: np.ndarray, dtrain: xgb.DMatrix) -> tuple[str, float]:
    return 'MCC', eval_mcc(dtrain.get_label(), y_prob)


class BlindHalfXGB(ClassifierMixin, BaseEstimator):
    """Lines 262–341: target means from the even rows, the booster on the odd rows."""

    def __init__(self, random_state: int = 6666, max_depth: int = 8, min_child_weight: int = 5) -> None:
        self.random_state = random_state
        self.max_depth = max_depth
        self.min_child_weight = min_child_weight

    def _encode(self, X: pd.DataFrame) -> pd.DataFrame:
        out = X.reset_index(drop=True).copy()
        for col in [c for c in ENCODED if c in out.columns]:
            out[col] = leave_one_out(self.visible_, self.visible_y_, out, col)
        return out[[c for c in FEATURES if c in out.columns]].astype(float)

    def fit(self, X: pd.DataFrame, y: Any) -> "BlindHalfXGB":
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        self.visible_, self.visible_y_ = X.iloc[::2], y[::2]
        blind, blind_y = self._encode(X.iloc[1::2]), y[1::2]
        params = {'objective': "binary:logistic", 'eta': 0.0125, 'max_depth': self.max_depth,
                  'subsample': 0.9, 'colsample_bytree': 0.9, 'min_child_weight': self.min_child_weight,
                  'base_score': 0.005, 'seed': self.random_state, 'nthread': N_JOBS}
        dvisibletrain = xgb.DMatrix(blind, blind_y)
        watchlist = [(dvisibletrain, 'train'), (dvisibletrain, 'val')]
        self.booster_ = xgb.train(params, dvisibletrain, num_boost_round=95, evals=watchlist,
                                  early_stopping_rounds=20, custom_metric=mcc_eval, maximize=True,
                                  verbose_eval=False)
        self.limit_ = self.booster_.best_iteration + 1
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        positive = self.booster_.predict(xgb.DMatrix(self._encode(X)), iteration_range=(0, self.limit_))
        return np.column_stack([1 - positive, positive])


def author_columns(ids: pd.Series) -> pd.DataFrame:
    """The categorical and date columns and the mindate of the given Ids (l. 41–83, 184–214)."""
    folder = frame_cli.DATA_DIR / COMPETITION / "data"
    wanted = set(ids)
    cats = [chunk[chunk['Id'].isin(wanted)]
            for chunk in pd.read_csv(folder / "train_categorical.csv.zip", usecols=['Id', *CATEGORICAL],
                                     chunksize=CHUNKSIZE, low_memory=False)]
    header = list(pd.read_csv(folder / "train_date.csv.zip", nrows=1).columns)
    useful = useful_date_features(header)
    stations = [f for f in useful if f != 'Id']
    dates = []
    for chunk in pd.read_csv(folder / "train_date.csv.zip", usecols=sorted(set(useful) | set(DATES)),
                             chunksize=CHUNKSIZE, low_memory=False):
        chunk = chunk[chunk['Id'].isin(wanted)]
        part = chunk[['Id', *DATES]].copy()
        part['mindate'] = chunk[stations].min(axis=1).to_numpy()
        dates.append(part)
    table = pd.concat(cats).merge(pd.concat(dates), on='Id')
    return table.set_index('Id').reindex(ids.to_numpy())


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    extra = author_columns(frame['Id']).reset_index(drop=True)
    frame = pd.concat([frame, extra.set_index(frame.index)], axis=1)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    return Pipeline([("features", MindateFeatures()), ("model", BlindHalfXGB())])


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
