"""CES adapter: Kaggle kernel alexxanderlarko/scirpus-extreme-bayes-faron1010 (E70).

bosch-production-line-performance: whether a part fails quality control. The kernel's
script re-expressed as a scikit-learn Pipeline; the script itself is not executed. Line
numbers are those of scirpus-extreme-bayes-faron1010.py.

  load     — the shared frame holds train_numeric only; the author also reads
             train_categorical (7 listed columns) and train_date (5 listed columns,
             l. 178–245), and from train_date one number per part, mindate, the
             earliest of its "useful" date columns: every S24/S25 column and the first
             column of each other station in the file's order (l. 9–83). The listed
             columns and mindate depend on the part's own row alone, so they are read
             once from the competition's files for the frame's Ids and kept as frame
             columns.
  features — over the training and test rows together, training part first (l. 86–95):
             rows sorted by mindate and Id, mindate_id_diff the difference of Id to the
             previous row in that order, mindate_id_diff_reverse minus the difference to
             the next; joined back by Id (l. 247–248). The model sees the 7 categorical,
             5 date and 10 numeric columns, each file's columns in file order (read_csv
             usecols keeps file order), then mindate and the two differences (l. 272–274).
  model    — "Extreme Bayes" (l. 159–175, 250–265): the training rows in their order are
             split into the even positions ("visible", l. 251) and the odd ones ("blind",
             l. 252); each categorical and date column of the blind rows is replaced by the
             mean Response of its value among the visible rows (values seen more than 10
             times), leave-one-out corrected with the row's own Response,
             (m·N − y)/(N − 1) with N the number of blind rows, gaps filled with the mean of
             the column so built (l. 172–175). The test rows get the same with Response 0
             (l. 250), N the number of test rows and their own mean as fill. xgb.train
             (binary:logistic, eta 0.021, max_depth 7, colsample_bytree 0.82,
             min_child_weight 3, base_score 0.005, seed 0) on the blind rows only, up to 50
             rounds, stopping after 20 rounds without a better MCC (best threshold, l.
             97–142) on the blind rows themselves; the test is predicted with the best
             iteration's trees (l. 276–330). The visible rows only feed the encoding.

Not carried over: the printed training MCC and threshold (l. 313–321, 334–338), feature
importance (l. 145–156, 331–332), the 0.08 threshold of xgbsubmission (l. 352–356), since
the decision is taken at the class share (20.10/5); the submission files. The encoding
uses the training part's target only (02.11 c): the test rows enter it with Response 0.

On today's libraries (20.10/7), as in the E71 check of the original: xgboost takes the
author's MCC as custom_metric and the tree limit as iteration_range.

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

NAME = "alexxanderlarko/scirpus-extreme-bayes-faron1010"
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
DATE = ['L3_S30_D3496', 'L3_S30_D3501', 'L3_S30_D3506', 'L3_S30_D3511', 'L3_S30_D3516']
NUMERIC = ['L1_S24_F1604', 'L1_S24_F1632', 'L1_S24_F1695', 'L1_S24_F1723', 'L1_S24_F1846',
           'L3_S29_F3407', 'L3_S32_F3850', 'L3_S33_F3855', 'L3_S33_F3865', 'L3_S38_F3952']
MINDATE = ['mindate', 'mindate_id_diff', 'mindate_id_diff_reverse']
FEATURES = CATEGORICAL + DATE + NUMERIC + MINDATE


class MindateFeatures(BaseEstimator, TransformerMixin):
    """Lines 86–95 and 247–248 over every row at once, in the order given."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "MindateFeatures":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df_mindate = X[['Id', 'mindate']].copy()
        df_mindate.sort_values(by=['mindate', 'Id'], inplace=True)
        df_mindate['mindate_id_diff'] = df_mindate.Id.diff()
        midr = np.full_like(df_mindate.mindate_id_diff.values, np.nan)
        midr[0:-1] = -df_mindate.mindate_id_diff.values[1:]
        df_mindate['mindate_id_diff_reverse'] = midr
        rows = X[['Id'] + CATEGORICAL + DATE + NUMERIC].reset_index(drop=True)
        return rows.merge(df_mindate, on='Id')[FEATURES]


def _outcomes(data1: pd.DataFrame, column: str) -> pd.DataFrame:
    """Lines 160–165: mean Response per value, values seen more than 10 times."""
    grp_outcomes = data1.groupby(column)['Response'].mean().reset_index()
    grp_count = data1.groupby(column)['Response'].count().reset_index()
    grp_outcomes['cnt'] = grp_count.Response
    grp_outcomes = grp_outcomes[grp_outcomes.cnt > 10]
    return grp_outcomes.drop('cnt', axis=1)


def _leave_one_out(grp_outcomes: pd.DataFrame, data2: pd.DataFrame, column: str) -> np.ndarray:
    """Lines 166–175."""
    outcomes = data2['Response'].values
    x = pd.merge(data2[[column, 'Response']], grp_outcomes, suffixes=('x_', ''),
                 how='left', on=column)['Response']
    x = ((x * x.shape[0]) - outcomes) / (x.shape[0] - 1)
    return x.fillna(x.mean()).values


def _eval_mcc(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Lines 97–136, the best MCC over thresholds."""
    idx = np.argsort(y_prob)
    y_true_sort = y_true[idx]
    n = y_true.shape[0]
    nump = 1.0 * np.sum(y_true)
    numn = n - nump
    tp, tn, fp, fn = nump, 0.0, numn, 0.0
    best_mcc = 0.0
    for i in range(n):
        if y_true_sort[i] == 1:
            tp -= 1.0
            fn += 1.0
        else:
            fp -= 1.0
            tn += 1.0
        sup = tp * tn - fp * fn
        inf = (tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)
        new_mcc = 0 if inf == 0 else sup / np.sqrt(inf)
        if new_mcc >= best_mcc:
            best_mcc = new_mcc
    return best_mcc


def _mcc_eval(y_prob: np.ndarray, dtrain: xgb.DMatrix) -> tuple[str, float]:
    return 'MCC', _eval_mcc(dtrain.get_label(), y_prob)


class ExtremeBayesXGB(ClassifierMixin, BaseEstimator):
    """Lines 250–265 and 276–330: leave-one-out encoding from the visible half, XGBoost on the blind half."""

    def __init__(self, random_state: int = 0, max_depth: int = 7, min_child_weight: int = 3) -> None:
        self.random_state = random_state
        self.max_depth = max_depth
        self.min_child_weight = min_child_weight

    def fit(self, X: pd.DataFrame, y: Any) -> "ExtremeBayesXGB":
        self.classes_ = np.unique(y)
        data = X.reset_index(drop=True).copy()
        data['Response'] = np.asarray(y)
        visible, blind = data[::2], data[1::2].copy()
        self.outcomes_ = {c: _outcomes(visible, c) for c in CATEGORICAL + DATE}
        for column, grp in self.outcomes_.items():
            blind[column] = _leave_one_out(grp, blind, column)
        params = {'objective': "binary:logistic", 'eta': 0.021, 'max_depth': self.max_depth,
                  'colsample_bytree': 0.82, 'min_child_weight': self.min_child_weight,
                  'base_score': 0.005, 'silent': True, 'seed': self.random_state, 'nthread': N_JOBS}
        dtrain = xgb.DMatrix(blind[FEATURES], blind.Response)
        self.booster_ = xgb.train(params, dtrain, num_boost_round=50,
                                  evals=[(dtrain, 'train'), (dtrain, 'val')],
                                  early_stopping_rounds=20, custom_metric=_mcc_eval,
                                  maximize=True, verbose_eval=False)
        self.limit_ = self.booster_.best_iteration + 1
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        test = X.reset_index(drop=True).copy()
        test['Response'] = 0
        for column, grp in self.outcomes_.items():
            test[column] = _leave_one_out(grp, test, column)
        positive = self.booster_.predict(xgb.DMatrix(test[FEATURES]), iteration_range=(0, self.limit_))
        return np.column_stack([1 - positive, positive])


def useful_date_features(columns: list[str]) -> list[str]:
    """Lines 11–37: Id, every S24/S25 column, the first column of each other station."""
    seen: set[int] = set()
    rv = []
    for f in columns:
        if f == 'Id' or 'S24' in f or 'S25' in f:
            rv.append(f)
            continue
        station = int(f.split('_')[1][1:])
        if station in seen:
            continue
        seen.add(station)
        rv.append(f)
    return rv


def author_columns(ids: pd.Series) -> pd.DataFrame:
    """The listed categorical and date columns and mindate (l. 41–83) for the given Ids."""
    folder = frame_cli.DATA_DIR / COMPETITION / "data"
    wanted = set(ids)
    parts = []
    for chunk in pd.read_csv(folder / "train_categorical.csv.zip", usecols=['Id'] + CATEGORICAL,
                             chunksize=CHUNKSIZE, low_memory=False):
        parts.append(chunk[chunk['Id'].isin(wanted)])
    categorical = pd.concat(parts).set_index('Id')
    date_path = folder / "train_date.csv.zip"
    useful = useful_date_features(list(pd.read_csv(date_path, nrows=0).columns))
    useful_dates = [c for c in useful if c != 'Id']
    parts = []
    for chunk in pd.read_csv(date_path, usecols=sorted(set(useful) | set(DATE)),
                             chunksize=CHUNKSIZE, low_memory=False):
        chunk = chunk[chunk['Id'].isin(wanted)]
        part = chunk[['Id'] + DATE].copy()
        part['mindate'] = chunk[useful_dates].min(axis=1).values
        parts.append(part)
    dates = pd.concat(parts).set_index('Id')
    return categorical.join(dates).reindex(ids.to_numpy())


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    extra = author_columns(frame['Id'])
    for column in extra.columns:
        frame[column] = extra[column].to_numpy()
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    return Pipeline([("features", MindateFeatures()), ("model", ExtremeBayesXGB())])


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
