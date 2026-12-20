"""CES adapter: Kaggle kernel frednavruzov/auto-feature-generation-featuretools-example (E70, 05.11.2026).

home-credit-default-risk: whether a client will have payment difficulties. The
notebook's model re-expressed as a scikit-learn Pipeline; the notebook is not executed.
Cell numbers are those of the .ipynb (0-based, as tools/to_script.py counts them).

  rows     — the first 30000 rows of the training part (cell 6, nrows=30000) and the
             first 90000 rows of previous_application.csv (cell 8, nrows=nrows*3), as
             the author reads them; the holdout takes the place of application_test.
  features — the author's featuretools code (cells 6, 8, 9, 12–14, 17, 23, 26–28) over
             the training rows and the holdout together, as the author runs it over
             train and test: int64 columns to int32 and float64 to float32 (cells 6, 8),
             365243 in the DAYS_ columns of the previous applications to NaN (cell 9),
             DAYS_DECISION turned into a date before 2018-06-11 (cell 13), FLAG_ and
             NFLAG_ columns categorical (cells 12, 14), Deep Feature Synthesis with
             depth 1, aggregations avg_time_between, time_since_last, num_unique, mean,
             sum, transform time_since_previous, cutoff 2018-06-11 for every client and a
             60-day training window (cells 23, 26), drop_duplicates (cell 27) and
             pd.factorize of the object columns over all rows (cell 28).
  model    — LightGBM gbdt, binary, lr 0.03, 31 leaves, depth 7, colsample_bytree 0.95,
             subsample 0.87 (no bagging_freq, so no bags), reg_alpha 0.04, reg_lambda 0.07,
             min_split_gain 0.022, min_child_weight 5 (cell 30); lgb.cv on AUC over
             StratifiedKFold(5) without shuffling, stopping after 10 rounds of no gain,
             then lgb.train on all training rows for int(5/4 of the cv rounds) (cell 31),
             predicting with every tree (cell 32).

The featuretools calls are written in the featuretools 1.x API (add_dataframe,
logical_types, target_dataframe_name), as the E71 original is patched (20.10/7); the
environment keeps pandas 2.3.3 because woodwork 0.31.0 does not work on pandas 3.
woodwork types the text and FLAG_ columns as pandas category, so cell 28 finds no
object column and LightGBM splits them as categories (the same in the original).
StratifiedKFold takes no random_state (it had no effect without shuffling) and lgb.train
runs without early_stopping_round (LightGBM 4 refuses it without a validation set). The
author fixes no LightGBM seed; the run seed is added to LightGBM's default seeds
(data_random_seed 1, feature_fraction_seed 2, bagging_seed 3, drop_seed 4,
objective_seed 5, extra_seed 6), so seed 0 is the author's run.
Not carried over: listing of the input folder and primitives, head() displays, the
features_only preview of cell 25 (its definitions are not used), the submission file.

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
ROC AUC, predictions are labels at the training part's class share (20.10/5).

Data: the competition's training frame as check-data built it (E65), cached as
<data_dir>/frame.parquet, and the first 90000 rows of previous_application.csv,
cached as <data_dir>/previous_application_head.parquet, on first load.
"""

import os
from pathlib import Path
from typing import Any

import featuretools as ft
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "frednavruzov/auto-feature-generation-featuretools-example"
COMPETITION = "home-credit-default-risk"
TASK = "binary"
TARGET = "TARGET"
METRIC = "roc_auc"
MSS_COLUMNS = ("DAYS_BIRTH", "DAYS_ID_PUBLISH", "DAYS_EMPLOYED")  # 20.10/4
# The LightGBM settings live inside the wrapper; mpfi moves them by name (PPS).
MODEL_PARAMS = ("max_depth", "min_child_samples")
SPLIT_SEED = kaggle.SPLIT_SEED
KEY = "SK_ID_CURR"

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))
NROWS = 30000
TODAY = pd.to_datetime("2018-06-11")
PREV_FILE = "previous_application_head.parquet"
DEFAULT_SEEDS = {"data_random_seed": 1, "feature_fraction_seed": 2, "bagging_seed": 3,
                 "drop_seed": 4, "objective_seed": 5, "extra_seed": 6}

# Set by load_frame: the side table lives next to the frame in the data folder.
_prev_path: Path | None = None


def load_frame(data_dir: Path) -> pd.DataFrame:
    global _prev_path
    data_dir = Path(data_dir)
    cache, prev = data_dir / "frame.parquet", data_dir / PREV_FILE
    if not prev.exists():
        folder = Path(kaggle.frame_cli.DATA_DIR) / COMPETITION / "data"
        head = pd.read_csv(folder / "previous_application.csv", engine="c",
                           low_memory=False, nrows=NROWS * 3)
        prev.parent.mkdir(parents=True, exist_ok=True)
        head.to_parquet(prev)
    _prev_path = prev
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    frame.to_parquet(cache)
    return frame


def _downcast(df: pd.DataFrame) -> pd.DataFrame:
    int_cols = df.select_dtypes(include=[np.int64]).columns
    float_cols = df.select_dtypes(include=[np.float64]).columns
    df[int_cols] = df[int_cols].astype(np.int32)
    df[float_cols] = df[float_cols].astype(np.float32)
    return df


class AuthorFeatures(BaseEstimator, TransformerMixin):
    """Cells 6–28: the applications joined with the previous applications by featuretools."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorFeatures":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        if _prev_path is None:
            raise RuntimeError("load_frame must run before the pipeline")
        df_joint = _downcast(X.copy())
        df_app_prev = _downcast(pd.read_parquet(_prev_path))
        days = [c for c in df_app_prev.columns if c.startswith('DAYS_')]
        df_app_prev[days] = df_app_prev[days].replace(365243, np.nan)

        es = ft.EntitySet('application_data')
        es.add_dataframe(
            dataframe_name='apps', dataframe=df_joint, index=KEY,
            logical_types={f: 'Categorical' for f in df_joint.columns if f.startswith('FLAG_')},
        )
        df_app_prev['DAYS_DECISION'] = TODAY + pd.to_timedelta(df_app_prev['DAYS_DECISION'], unit='d')
        es.add_dataframe(
            dataframe_name='prev_apps', dataframe=df_app_prev, index='SK_ID_PREV',
            time_index='DAYS_DECISION',
            logical_types={f: 'Categorical' for f in df_app_prev.columns if f.startswith('NFLAG_')},
        )
        es.add_relationship('apps', KEY, 'prev_apps', KEY)

        cutoff_times = pd.DataFrame(df_joint[KEY])
        cutoff_times['time'] = TODAY
        es.add_last_time_indexes()
        fm, _ = ft.dfs(
            entityset=es, target_dataframe_name="apps",
            agg_primitives=["avg_time_between", "time_since_last", "num_unique", "mean", "sum"],
            trans_primitives=["time_since_previous"],
            max_depth=1, cutoff_time=cutoff_times, training_window=ft.Timedelta(60, "d"),
            max_features=1000, chunk_size=4000, verbose=False,
        )
        fm = fm.drop_duplicates()
        for c in fm.select_dtypes(include=['object']).columns:
            fm[c], _ = pd.factorize(fm[c])
        return fm


class CVLightGBM(ClassifierMixin, BaseEstimator):
    """Cells 30–32: rounds chosen by lgb.cv, then one booster on all rows for 5/4 of them."""

    def __init__(self, params: dict[str, Any] | None = None, random_state: int = 0,
                 max_depth: int = 7, min_child_samples: int = 20) -> None:
        self.params = params
        self.random_state = random_state
        self.max_depth = max_depth
        self.min_child_samples = min_child_samples

    def fit(self, X: pd.DataFrame, y: Any) -> "CVLightGBM":
        y = pd.Series(np.asarray(y))
        self.classes_ = np.unique(y)
        seeds = {k: v + self.random_state for k, v in DEFAULT_SEEDS.items()}
        params = {**(self.params or {}), **seeds, "num_threads": N_JOBS, "verbose": -1,
                  "max_depth": self.max_depth, "min_child_samples": self.min_child_samples}
        data_tr = lgb.Dataset(data=X, label=y)
        skf = StratifiedKFold(5)
        cv_results = lgb.cv(params, data_tr, metrics=['auc'], folds=skf.split(X, y))
        params['num_iteration'] = int(len(cv_results['valid auc-mean']) * 5 / 4)
        # LightGBM 4 raises on early stopping without a validation set (20.10/7)
        params.pop('early_stopping_round')
        self.booster_ = lgb.train(params, data_tr)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        positive = self.booster_.predict(X)
        return np.column_stack([1 - positive, positive])

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.classes_[(self.predict_proba(X)[:, 1] >= 0.5).astype(int)]


PARAMS = {
    'application': 'binary', 'boosting': 'gbdt', 'learning_rate': 0.03, 'num_leaves': 31,
    'early_stopping_round': 10, 'num_iteration': 2500, 'colsample_bytree': .95,
    'subsample': .87, 'reg_alpha': 0.04, 'reg_lambda': 0.07, 'min_split_gain': 0.022,
    'min_child_weight': 5,
}


def build_pipeline() -> Pipeline:
    return Pipeline([("features", AuthorFeatures()), ("model", CVLightGBM(dict(PARAMS)))])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    train, held = frame.loc[~test].iloc[:NROWS], frame.loc[test]
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    prepare, model = pipeline[:-1], pipeline.steps[-1][1]
    fm = prepare.fit_transform(pd.concat([train, held]).drop(columns=[TARGET]))
    fm_train = fm[fm.index.isin(train[KEY])]
    fm_test = fm[fm.index.isin(held[KEY])]
    # cell 30 labels the matrix rows by position with the first nrows rows read
    model.fit(fm_train, train[TARGET].to_numpy())
    probabilities = model.predict_proba(fm_test)[:, 1]
    order = pd.Index(held[KEY]).get_indexer(fm_test.index)
    ids = held.index.to_numpy()[order]
    truth = held[TARGET].to_numpy()[order]
    metric = roc_auc_score(truth, probabilities)
    labels = kaggle.labels_at_share(probabilities, float(frame.loc[~test, TARGET].mean()))
    return RunResult(float(metric), ids, labels)
