"""CES adapter: Kaggle kernel eliotbarr/stacking-test-sklearn-xgboost-catboost-lightgbm (E70, 02.11.2026).

home-credit-default-risk: whether a client will have payment difficulties. The
script's stack re-expressed as a scikit-learn Pipeline; the script is not executed.
Line numbers are those of stacking-test-sklearn-xgboost-catboost-lightgbm.py.

  frame    — application_train joined with per-client means of previous_application
             (lines 58–67): every text column of that table replaced by its pd.factorize
             code (a gap is -1 and is averaged as such), the table averaged per client,
             SK_ID_PREV dropped and nb_app, the client's number of previous applications,
             appended. These are the author's data, not fitted to the application rows, so
             they are columns of the frame ("prev_" prefix), after the application's
             columns, in the author's order; MSS disturbs the competition's own columns
             (20.10/4).
  encode   — the application's text columns as pd.factorize codes of the training part,
             the holdout coded by the same uniques (get_indexer, unseen and gaps -1;
             lines 41–47); SK_ID_CURR dropped (lines 78–82); every gap filled with 0 after
             the join (lines 72–73), clients without previous applications included.
  model    — out-of-fold stacking (lines 84–151, 209–233): KFold(3, shuffle, random_state
             seed) over the rows it is trained on; in each fold, in this order, xgboost
             (xgb.train, binary:logistic, eta 0.075, max_depth 4, subsample 0.7,
             colsample_bytree 0.7, min_child_weight 1, 200 rounds, seed), ExtraTrees (200,
             max_features 0.5, max_depth 12, min_samples_leaf 2), RandomForest (200,
             max_features 0.2, max_depth 12, min_samples_leaf 2) and CatBoost (200
             iterations, lr 0.5, depth 3, l2_leaf_reg 40, Bernoulli subsample 0.7,
             scale_pos_weight 5, eval_metric AUC, od_type Iter, no eval set) are fitted;
             their out-of-fold probabilities train a LogisticRegression with default
             settings, and on new rows each base model's input to it is the mean of its
             three fold models (oof_test, line 150). The author's single SEED (0) seeds
             the folds and all four models; here the run's model seed does.

Not carried over: the LightGBM wrapper and its parameters (lines 108–118, 196–207, 213)
— `lg` is built but never stacked; the printed out-of-fold RMSEs and shapes (lines
220–228); application_test and the submission (lines 27, 233–235). The commented-out
column report (lines 30–39) is not code.

The author factorizes the whole previous_application table; here it is read only for
the clients in the frame, so codes follow first appearance among their rows (the E71
original gets the same rows). xgboost's unused 'silent' key is passed as written.
Threads: CES_N_JOBS for the forests (author 16), xgboost and CatBoost (author all cores);
CatBoost's training log is off.

Behaviour on today's libraries (20.10/7), the same as the E71 check gives the original:
LogisticRegression() defaults to lbfgs (the author's sklearn to liblinear).

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
ROC AUC, predictions are labels at the training part's class share (20.10/5).

Data: the competition's training frame as check-data built it (E65) with the
previous-application means, cached as <data_dir>/frame.parquet on first load.
"""

import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xgboost as xgb
from catboost import CatBoostClassifier
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "eliotbarr/stacking-test-sklearn-xgboost-catboost-lightgbm"
COMPETITION = "home-credit-default-risk"
TASK = "binary"
TARGET = "TARGET"
METRIC = "roc_auc"
MSS_COLUMNS = ("DAYS_BIRTH", "DAYS_ID_PUBLISH", "DAYS_EMPLOYED")  # 20.10/4
# The base models are built inside the stack; mpfi moves their depths by name (PPS).
MODEL_PARAMS = ("xgb_max_depth", "rf_max_depth")
SPLIT_SEED = kaggle.SPLIT_SEED
KEY = "SK_ID_CURR"
PREFIX = "prev_"

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))


def _is_text(column: pd.Series) -> bool:
    return column.dtype == object or pd.api.types.is_string_dtype(column)


def _previous_means(path: Path, clients: set[int]) -> pd.DataFrame:
    prev = pd.read_csv(path, low_memory=False)
    prev = prev[prev[KEY].isin(clients)].reset_index(drop=True)
    for column in [c for c in prev.columns if _is_text(prev[c])]:
        prev[column], _ = pd.factorize(prev[column])
    avg_prev = prev.groupby(KEY).mean()
    cnt_prev = prev[[KEY, "SK_ID_PREV"]].groupby(KEY).count()
    avg_prev["nb_app"] = cnt_prev["SK_ID_PREV"]
    return avg_prev.drop(columns=["SK_ID_PREV"])


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    folder = Path(kaggle.frame_cli.DATA_DIR) / COMPETITION / "data"
    means = _previous_means(folder / "previous_application.csv", set(frame[KEY]))
    frame = frame.merge(means.add_prefix(PREFIX), left_on=KEY, right_index=True, how="left")
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


class FactorizeAndFill(BaseEstimator, TransformerMixin):
    """Lines 41–47, 72–82: codes of the training part's text values, then gaps to 0."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "FactorizeAndFill":
        self.uniques_ = {
            c: pd.Index(pd.factorize(X[c])[1])
            for c in X.columns
            if not c.startswith(PREFIX) and _is_text(X[c])
        }
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = X.drop(columns=[KEY], errors="ignore").copy()
        for column, uniques in self.uniques_.items():
            out[column] = uniques.get_indexer(out[column])
        return out.fillna(0).reset_index(drop=True)


ET_PARAMS = {"n_estimators": 200, "max_features": 0.5, "min_samples_leaf": 2}
RF_PARAMS = {"n_estimators": 200, "max_features": 0.2, "min_samples_leaf": 2}
XGB_PARAMS = {"colsample_bytree": 0.7, "silent": 1, "subsample": 0.7, "learning_rate": 0.075,
              "objective": "binary:logistic", "num_parallel_tree": 1, "min_child_weight": 1}
XGB_ROUNDS = 200
CB_PARAMS = {"iterations": 200, "learning_rate": 0.5, "l2_leaf_reg": 40,
             "bootstrap_type": "Bernoulli", "subsample": 0.7, "scale_pos_weight": 5,
             "eval_metric": "AUC", "od_type": "Iter", "allow_writing_files": False}


class _Xgb:
    """XgbWrapper, lines 121–132."""

    def __init__(self, params: dict[str, Any], rounds: int) -> None:
        self.params, self.rounds = params, rounds

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> "_Xgb":
        self.booster_ = xgb.train(self.params, xgb.DMatrix(X, label=y), self.rounds)
        return self

    def positive(self, X: pd.DataFrame) -> np.ndarray:
        return self.booster_.predict(xgb.DMatrix(X))


class _Proba:
    """SklearnWrapper and CatboostWrapper, lines 86–106."""

    def __init__(self, model: Any) -> None:
        self.model = model

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> "_Proba":
        self.model.fit(X, y)
        return self

    def positive(self, X: pd.DataFrame) -> np.ndarray:
        return self.model.predict_proba(X)[:, 1]


class OofStack(ClassifierMixin, BaseEstimator):
    """Lines 84–151, 209–233: four models stacked out of fold under a logistic regression."""

    def __init__(self, n_folds: int = 3, xgb_max_depth: int = 4, et_max_depth: int = 12,
                 rf_max_depth: int = 12, cb_depth: int = 3, random_state: int = 0) -> None:
        self.n_folds = n_folds
        self.xgb_max_depth = xgb_max_depth
        self.et_max_depth = et_max_depth
        self.rf_max_depth = rf_max_depth
        self.cb_depth = cb_depth
        self.random_state = random_state

    def _base_models(self) -> list[Any]:
        seed = self.random_state
        return [
            _Xgb({"seed": seed, **XGB_PARAMS, "max_depth": self.xgb_max_depth,
                  "nthread": N_JOBS}, XGB_ROUNDS),
            _Proba(ExtraTreesClassifier(n_jobs=N_JOBS, max_depth=self.et_max_depth,
                                        random_state=seed, **ET_PARAMS)),
            _Proba(RandomForestClassifier(n_jobs=N_JOBS, max_depth=self.rf_max_depth,
                                          random_state=seed, **RF_PARAMS)),
            _Proba(CatBoostClassifier(depth=self.cb_depth, random_seed=seed,
                                      thread_count=N_JOBS, logging_level="Silent",
                                      **CB_PARAMS)),
        ]

    def fit(self, X: pd.DataFrame, y: Any) -> "OofStack":
        X = X.reset_index(drop=True)
        y = pd.Series(np.asarray(y))
        self.classes_ = np.unique(y)
        kf = KFold(n_splits=self.n_folds, shuffle=True, random_state=self.random_state)
        folds = list(kf.split(X))
        n_models = len(self._base_models())
        oof = np.zeros((len(X), n_models))
        self.fold_models_: list[list[Any]] = []
        for j in range(n_models):
            fitted = []
            for train_index, test_index in folds:
                model = self._base_models()[j]
                model.fit(X.loc[train_index], y.loc[train_index])
                oof[test_index, j] = model.positive(X.loc[test_index])
                fitted.append(model)
            self.fold_models_.append(fitted)
        self.meta_ = LogisticRegression().fit(oof, y)
        return self

    def _meta_features(self, X: pd.DataFrame) -> np.ndarray:
        X = X.reset_index(drop=True)
        return np.column_stack([
            np.mean([m.positive(X) for m in fitted], axis=0) for fitted in self.fold_models_
        ])

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return self.meta_.predict_proba(self._meta_features(X))

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.classes_[(self.predict_proba(X)[:, 1] >= 0.5).astype(int)]


def build_pipeline() -> Pipeline:
    return Pipeline([("encode", FactorizeAndFill()), ("model", OofStack())])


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
