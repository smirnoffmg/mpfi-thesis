"""CES adapter: Kaggle kernel emphymachine/failure-prediction-pjt (E70, 05.11.2026).

bosch-production-line-performance: whether a part fails quality control. The notebook's
model re-expressed as a scikit-learn Pipeline; the notebook is not executed. Cell numbers
are those of failure-prediction-pjt.ipynb (flags of cell 4: feature_reducing 'fi',
online False, sampling 'under'; the other branches never run).

  load     — the shared frame holds train_numeric only; the author also reads train_date,
             the first date column of every station (cell 10: `datecols`, 52 columns in file
             order). Those raw columns are joined to the frame by Id at load.
  features — cells 13 and 55: start_station, the number of the first station in datecols
             order with a date, end_station the last (-1 without any), time_diff the latest
             minus the earliest of the datecols; with the 14 numeric columns of cell 23 (the
             first 15 names of a list taken from aakashveera's GitHub notebook, one of them
             Id), in file order, numeric gaps 0 (cells 24, 57). Id is dropped (cells 31, 57).
  model    — fit (cells 30–34, 45, 46, 59): training rows without a time_diff are dropped
             (cell 30); the normal parts are undersampled to N = 300000 with random_state 42
             and the failures appended (cell 31); stations become int8 (cell 34); an Optuna
             study of 30 trials maximises the mean MCC of LGBMClassifier(n_estimators 200–500,
             max_depth 10–15, num_leaves 127/255/511, learning_rate 0.001–0.01) over a
             StratifiedKFold(5, shuffle, random_state 42) of those rows (cells 45, 46), and
             LGBMClassifier with the best trial's parameters is refitted on all of them
             (cell 59). predict: holdout gaps, time_diff included, become 0 (cell 57).

Undersampling (cell 31): N = 300000 was typed for Kaggle's 1.18 M rows; our training part
has about 79 500 normal parts, and pandas refuses a sample larger than the population, so
N is capped at their number (decision 02.11 (e), the same patch in the original). The sample
is then every normal row in the order random_state 42 shuffles it.

Seeds: the author gives the Optuna sampler no seed (01.11 (a)): the run's model seed seeds
the TPE sampler; LightGBM's default seeds are replaced by the run seed (with no bagging and
no feature fraction they draw nothing). The fixed random_state 42 of the undersample and the
folds stays.

Not carried over: EDA and plots (cells 5, 10–12, 16, 27, 47–50), the first LightGBM on an
80/20 split and its MCC (cells 36–40; it feeds only the confusion matrix of cell 61), the
MCC of the final model on its own rows (cell 60, a syntax error as written) and the
confusion matrix (cell 61), the submission (cells 62, 63). The author submits hard labels
of `predict`; the competition is scored here by ROC AUC, so the adapter returns the
probabilities of the positive class.

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
ROC AUC, predictions are labels at the training part's class share (20.10/5).
"""

import os
from pathlib import Path
from typing import Any

import numpy as np
import optuna
import pandas as pd
from lightgbm.sklearn import LGBMClassifier
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.metrics import matthews_corrcoef, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline

from ces_runner import kaggle
from ces_runner.adapter import RunResult
from kaggle_frame import cli as frame_cli

NAME = "emphymachine/failure-prediction-pjt"
COMPETITION = "bosch-production-line-performance"
TASK = "binary"
TARGET = "Response"
METRIC = "roc_auc"
MSS_COLUMNS = ("L1_S24_F1316", "L1_S25_F2877", "L1_S24_F1255")  # 20.10/4
# The LightGBM models are built inside the study, out of reach of mpfi's own choice.
MODEL_PARAMS = ("n_trials", "n_sample")
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))
DATE_FILE = "train_date.csv.zip"
USECOLS = ['Id',
           'L3_S30_F3514', 'L0_S9_F200', 'L3_S29_F3430', 'L0_S11_F314',
           'L0_S0_F18', 'L3_S35_F3896', 'L0_S12_F350', 'L3_S36_F3918',
           'L0_S0_F20', 'L3_S30_F3684', 'L1_S24_F1632', 'L0_S2_F48',
           'L3_S29_F3345', 'L0_S18_F449', 'L0_S21_F497', 'L3_S29_F3433',
           'L3_S30_F3764', 'L0_S1_F24', 'L3_S30_F3554', 'L0_S11_F322',
           'L3_S30_F3564', 'L3_S29_F3327', 'L0_S2_F36', 'L0_S9_F180',
           'L3_S33_F3855', 'L0_S0_F4', 'L0_S21_F477', 'L0_S5_F114',
           'L0_S6_F122', 'L1_S24_F1122', 'L0_S9_F165', 'L0_S18_F439',
           'L1_S24_F1490', 'L0_S6_F132', 'L3_S29_F3379', 'L3_S29_F3336',
           'L0_S3_F80', 'L3_S30_F3749', 'L1_S24_F1763', 'L0_S10_F219',
           'Response'][:15]


def _date_path() -> Path:
    return frame_cli.DATA_DIR / COMPETITION / "data" / DATE_FILE


def date_columns(columns: list[str]) -> list[str]:
    """Cell 10: the first date column of each station, in file order, Id left out."""
    stations = pd.Series(columns).str.split('_', expand=True)[1]
    return [columns[i] for i in stations.drop_duplicates().index[1:]]


def _dates_for(ids: pd.Series) -> pd.DataFrame:
    header = list(pd.read_csv(_date_path(), nrows=0).columns)
    datecols = date_columns(header)
    wanted = set(ids)
    parts = [chunk[chunk['Id'].isin(wanted)]
             for chunk in pd.read_csv(_date_path(), usecols=['Id', *datecols], chunksize=300000)]
    return pd.concat(parts)[['Id', *datecols]]


class StationFeatures(BaseEstimator, TransformerMixin):
    """Cells 13, 23, 24, 55–57: the 14 numeric columns and the three date features."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "StationFeatures":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        datecols = [c for c in X.columns if '_D' in c]
        chunk = X[datecols].reset_index(drop=True)
        start = pd.Series(-1, index=chunk.index)
        end = pd.Series(-1, index=chunk.index)
        for col in datecols:
            station_num = int(col.split("_")[1][1:])
            notnulls = ~chunk[col].isnull()
            start.loc[notnulls & (start == -1)] = station_num
            end.loc[notnulls] = station_num
        numeric = [c for c in X.columns if c in USECOLS and c != 'Id']
        out = X[numeric].reset_index(drop=True).fillna(0)
        out['start_station'] = start
        out['end_station'] = end
        out['time_diff'] = chunk.max(axis=1) - chunk.min(axis=1)
        return out


class UndersampledOptunaLGBM(ClassifierMixin, BaseEstimator):
    """Cells 30–34, 45, 46, 59: undersample, an Optuna study over LightGBM, refit on the best."""

    def __init__(self, n_sample: int = 300000, n_trials: int = 30, n_folds: int = 5,
                 random_state: int = 0) -> None:
        self.n_sample = n_sample
        self.n_trials = n_trials
        self.n_folds = n_folds
        self.random_state = random_state

    def _model(self, **params: Any) -> LGBMClassifier:
        return LGBMClassifier(**params, random_state=self.random_state, n_jobs=N_JOBS, verbose=-1)

    def fit(self, X: pd.DataFrame, y: Any) -> "UndersampledOptunaLGBM":
        rows = X.assign(Response=np.asarray(y)).dropna()
        normal = rows[rows.Response == 0]
        abnormal = rows[rows.Response == 1]
        normal = normal.sample(n=min(self.n_sample, len(normal)), random_state=42)
        temp = pd.concat([normal, abnormal])
        X_s = temp.drop(columns=["Response"])
        y_s = temp.Response
        X_s['start_station'] = X_s.start_station.astype(np.int8)
        X_s['end_station'] = X_s.end_station.astype(np.int8)
        self.classes_ = np.unique(y_s)

        def optimizer(trial: optuna.Trial) -> float:
            model = self._model(n_estimators=trial.suggest_int('n_estimators', 200, 500),
                                max_depth=trial.suggest_int('max_depth', 10, 15),
                                num_leaves=trial.suggest_categorical('num_leaves', [127, 255, 511]),
                                learning_rate=trial.suggest_float('learning_rate', 0.001, 0.01))
            folds = StratifiedKFold(n_splits=self.n_folds, shuffle=True, random_state=42)
            scores = []
            for train_idx, val_idx in folds.split(X_s, y_s):
                model.fit(X_s.iloc[train_idx, :], y_s.iloc[train_idx])
                preds = model.predict(X_s.iloc[val_idx, :])
                scores.append(matthews_corrcoef(y_s.iloc[val_idx], preds))
            return float(np.mean(scores))

        optuna.logging.set_verbosity(optuna.logging.WARNING)
        study = optuna.create_study(direction="maximize",
                                    sampler=optuna.samplers.TPESampler(seed=self.random_state))
        study.optimize(optimizer, n_trials=self.n_trials)
        self.best_params_ = study.best_trial.params
        self.model_ = self._model(**self.best_params_).fit(X_s, y_s)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return self.model_.predict_proba(X.fillna(0))

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.model_.predict(X.fillna(0))


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    frame = frame.merge(_dates_for(frame['Id']), on='Id', how='left')
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    return Pipeline([("features", StationFeatures()), ("model", UndersampledOptunaLGBM())])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    features = frame.drop(columns=[TARGET])
    pipeline.fit(features.loc[~test], frame.loc[~test, TARGET])
    probabilities = pipeline.predict_proba(features.loc[test])[:, 1]
    metric = roc_auc_score(frame.loc[test, TARGET], probabilities)
    labels = kaggle.labels_at_share(probabilities, float(frame.loc[~test, TARGET].mean()))
    return RunResult(float(metric), frame.index[test].to_numpy(), labels)
