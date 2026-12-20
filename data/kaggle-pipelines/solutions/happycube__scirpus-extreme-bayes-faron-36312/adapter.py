"""CES adapter: Kaggle kernel happycube/scirpus-extreme-bayes-faron-36312 (E70, 03.11.2026).

bosch-production-line-performance: whether a part fails quality control. The kernel's
script re-expressed as a scikit-learn Pipeline; the script itself is not executed. Line
numbers are those of scirpus-extreme-bayes-faron-36312.py.

  load     — the shared frame holds train_numeric only; the author also reads seven
             columns of train_categorical and five of train_date (l. 178–245), and from
             train_date one number per part, mindate, the earliest of the "useful" date
             columns: the first column of every station plus all of stations 24 and 25
             (l. 11–83). Each depends on the part's own row alone, so they are read once
             for the frame's Ids and kept as frame columns.
  features — over the training and test rows together (l. 86–95): rows sorted by mindate
             and Id; mindate_id_diff is the difference of Id to the previous row in that
             order, mindate_id_diff_reverse minus the difference to the next; joined back
             by Id (l. 247–248). The model sees the categorical, date and numeric columns
             in file order and the three mindate columns; Id is dropped (l. 272–274).
  model    — the training part is halved by position: even rows ("visible") only give
             target means, odd rows ("blind") are trained on (l. 251–252). Every listed
             categorical and date column of the blind half and of the test rows is
             replaced by the mean Response of its value among the visible rows; a value
             the visible rows lack takes the mean of the encoded column over the rows
             being encoded, blind or test apart (LeaveOneOut with useLOO False,
             l. 159–175, 254–261; decision 02.11/c). Then xgb.train on the blind half
             (binary:logistic, eta 0.021, depth 7, colsample_bytree 0.82,
             min_child_weight 3, base_score 0.005, seed 0) for up to 50 rounds, stopping
             after 20 rounds without a better best-threshold MCC on the blind half itself
             (l. 276–310), and test predictions with the trees up to the best round
             (l. 310, 326). The MCC is the author's eval_mcc (l. 106–136) without its
             Python loop: the same cumulative counts and formula, the same maximum.

Not carried over: the train-side MCC and matthews_corrcoef prints, the feature importance
(l. 315–321, 331–338) and the 0.08 threshold of xgbsubmission (l. 352–356), since the
decision is taken at the class share (20.10/5); the probability file rawxgbsubmission is
what is compared.

Behaviour on today's libraries (20.10/7), the same as the E71 check gives the original:
feval is custom_metric and ntree_limit is iteration_range in xgboost 3; the encoded
values replace the column (old pandas' df.loc[:, col] = values set a new array).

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

NAME = "happycube/scirpus-extreme-bayes-faron-36312"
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
NUMERIC = ['L1_S24_F1604', 'L1_S24_F1632', 'L1_S24_F1695', 'L1_S24_F1723', 'L1_S24_F1846',
           'L3_S29_F3407', 'L3_S32_F3850', 'L3_S33_F3855', 'L3_S33_F3865', 'L3_S38_F3952']
MINDATE = ['mindate', 'mindate_id_diff', 'mindate_id_diff_reverse']
FEATURES = CATEGORICAL + DATES + NUMERIC + MINDATE
ENCODED = CATEGORICAL + DATES


class MinDateFeatures(BaseEstimator, TransformerMixin):
    """Lines 86–95 and 247–248 over every row at once."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "MinDateFeatures":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        order = X[['Id', 'mindate']].sort_values(by=['mindate', 'Id'])
        diff = order['Id'].diff()
        reverse = np.full_like(diff.to_numpy(), np.nan)
        reverse[0:-1] = -diff.to_numpy()[1:]
        order['mindate_id_diff'] = diff
        order['mindate_id_diff_reverse'] = reverse
        out = X[CATEGORICAL + DATES + NUMERIC + ['mindate']].copy()
        out['mindate_id_diff'] = order['mindate_id_diff']
        out['mindate_id_diff_reverse'] = order['mindate_id_diff_reverse']
        return out


def eval_mcc(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """The author's best MCC over every threshold (l. 106–136), the loop as cumulative sums."""
    idx = np.argsort(y_prob)
    nump = 1.0 * np.sum(y_true)
    numn = len(idx) - nump
    # The author's counters take the label's dtype (float32 from DMatrix.get_label under
    # NumPy 2), and so does every product of the formula; the same precision here.
    dtype = np.asarray(nump).dtype
    ones = np.cumsum(y_true[idx] == 1).astype(dtype)
    zeros = np.arange(1, len(idx) + 1, dtype=dtype) - ones
    tp, fn = nump - ones, ones
    fp, tn = numn - zeros, zeros
    sup = tp * tn - fp * fn
    inf = (tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)
    with np.errstate(divide='ignore', invalid='ignore'):
        mccs = np.where(inf == 0, 0.0, sup / np.sqrt(inf))
    return float(max(0.0, mccs.max()))


def mcc_eval(y_prob: np.ndarray, dtrain: xgb.DMatrix) -> tuple[str, float]:
    return 'MCC', eval_mcc(dtrain.get_label(), y_prob)


def encode(data: pd.DataFrame, means: dict[str, pd.Series]) -> pd.DataFrame:
    """LeaveOneOut(visible, data, col, False) for every encoded column (l. 159–175)."""
    data = data.copy()
    for col, grp in means.items():
        x = data[col].map(grp).astype(float)
        data[col] = x.fillna(x.mean()).to_numpy()
    return data


class VisibleBlindXGB(ClassifierMixin, BaseEstimator):
    """Lines 251–261 and 276–326: target means from the even rows, XGBoost on the odd ones."""

    def __init__(self, random_state: int = 0, max_depth: int = 7, min_child_weight: int = 3) -> None:
        self.random_state = random_state
        self.max_depth = max_depth
        self.min_child_weight = min_child_weight

    def fit(self, X: pd.DataFrame, y: Any) -> "VisibleBlindXGB":
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        visible = X.iloc[::2].assign(Response=y[::2])
        self.means_ = {col: visible.groupby(col)['Response'].mean() for col in ENCODED}
        blind = encode(X.iloc[1::2], self.means_)
        params = {'objective': "binary:logistic", 'eta': 0.021, 'max_depth': self.max_depth,
                  'colsample_bytree': 0.82, 'min_child_weight': self.min_child_weight,
                  'base_score': 0.005, 'seed': self.random_state, 'nthread': N_JOBS}
        dtrain = xgb.DMatrix(blind[FEATURES], y[1::2])
        self.booster_ = xgb.train(params, dtrain, num_boost_round=50,
                                  evals=[(dtrain, 'train'), (dtrain, 'val')],
                                  early_stopping_rounds=20, custom_metric=mcc_eval,
                                  maximize=True, verbose_eval=False)
        self.limit_ = self.booster_.best_iteration + 1
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        test = encode(X, self.means_)
        positive = self.booster_.predict(xgb.DMatrix(test[FEATURES]), iteration_range=(0, self.limit_))
        return np.column_stack([1 - positive, positive])


def _read_for(path: Path, ids: set[int], usecols: list[str]) -> pd.DataFrame:
    parts = [chunk[chunk['Id'].isin(ids)]
             for chunk in pd.read_csv(path, usecols=usecols, chunksize=CHUNKSIZE, low_memory=False)]
    return pd.concat(parts).set_index('Id')


def useful_date_features(path: Path) -> list[str]:
    """Lines 11–37: Id, every column of stations 24 and 25, the first column of the others."""
    seen, rv = set(), []
    for f in pd.read_csv(path, nrows=0).columns:
        if f == 'Id' or 'S24' in f or 'S25' in f:
            rv.append(f)
            continue
        station = int(f.split('_')[1][1:])
        if station not in seen:
            seen.add(station)
            rv.append(f)
    return rv


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    folder = frame_cli.DATA_DIR / COMPETITION / "data"
    ids = set(frame['Id'])
    categorical = _read_for(folder / "train_categorical.csv.zip", ids, ['Id', *CATEGORICAL])
    useful = useful_date_features(folder / "train_date.csv.zip")
    dates = _read_for(folder / "train_date.csv.zip", ids, sorted(set(useful) | set(DATES)))
    mindate = dates[[c for c in useful if c != 'Id']].min(axis=1).rename('mindate')
    side = categorical.join(dates[DATES]).join(mindate).reindex(frame['Id'].to_numpy())
    frame = pd.concat([frame, side.reset_index(drop=True)], axis=1)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    return Pipeline([("features", MinDateFeatures()), ("model", VisibleBlindXGB())])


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
