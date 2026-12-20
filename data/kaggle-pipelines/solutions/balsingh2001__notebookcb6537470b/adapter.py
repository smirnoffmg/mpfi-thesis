"""CES adapter: Kaggle kernel balsingh2001/notebookcb6537470b (E70).

higgs-boson: whether an event is a Higgs boson decay (signal, Label "s") or background.
The notebook's last model re-expressed as a scikit-learn Pipeline; the notebook is not
executed. Cell numbers are those of notebookcb6537470b.ipynb.

The notebook is a sequence of attempts, each section reloading the data: an SVM on 15 000
rows (cells 16–32), XGBoost on them (33–43), XGBoost on 15 mutual-information features with
a submission (44–58), XGBoost and LightGBM on all 30 (60–66), and the "apply PCA" section
(67–85) that ends in the last submission, the 0.4/0.4/0.2 blend of cell 83. That blend is
what is carried over (21.10/1: the last submission of a model).

  rows     — the author's split of the training table, kept (cell 71, train_test_split
             test_size 0.2, random_state 42): the models are fitted on X_train, and X_test
             is their early-stopping set. Done in `run` on the training part of the shared
             split, in the frame's row order, as the original does on train_part.csv.
  columns  — EventId dropped and the 30 features as float (cell 70); Weight is not in the
             frame (a train-only column, 12.10/12), the author drops it in the same cell.
  missing  — -999, the dataset's missing code, becomes NaN and is filled with the median
             of X_train (cell 72; the same medians fill the test rows in cell 83).
  scale    — StandardScaler fitted on X_train (cell 72).
  select   — the 30 features ordered by mutual information with the label on X_train,
             (-mutual_info).argsort()[:30] (cells 73–74, the second a repeat of the first):
             all 30 kept, only the column order changes, which the column sampling of the
             boosters sees.
  model    — the blend of cell 83: 0.4 · XGBClassifier (2000 trees, depth 10, lr 0.01,
             subsample 0.8, colsample_bytree 0.8, min_child_weight 3, gamma 0.1, reg_alpha
             0.05, reg_lambda 1, logloss, early stopping after 50 rounds on X_test; cell 77)
             + 0.4 · LGBMClassifier (2000 trees, depth 10, lr 0.01, subsample 0.8 without
             bagging_freq, colsample_bytree 0.8, min_child_samples 20, reg_alpha 0.05,
             reg_lambda 1, early stopping after 50 rounds on X_test; cells 78, 80 — cell 80
             refits the same model on the same arrays) + 0.2 · the same XGBClassifier on
             PCA(n_components=0.99) of the ordered features (cells 75, 79).

The author seeds the split, PCA and both boosters with 42 and leaves mutual_info_classif
unseeded (decision 01.11 (a)); here every random_state, the mutual information's
included, takes the run's model seed, and the E71 original gets fixed seeds there
(original-env/patches.md). The split stays at the author's 42.

The labels "s"/"b" are coded 1/0 in the frame, so that a label at the class share
(20.10/5) is defined; the author maps them the same way (cell 70).

Not carried over: the earlier attempts and their submission (cells 0–66, overwritten by
cell 83 and refitted from scratch in cell 68 on), feature histograms (cells 3, 48), the
SVM on random data (cells 9–14, 49–51), the explained-variance plot of cell 75, ROC plots
and feature importance (cells 81–82), the accuracy summary on 5000 rows of X_test (84), the
tuned SVM fitted after the last submission on 30 000 rows (85), the RankOrder and Class
columns of the submission file (83).

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
ROC AUC (the competition's AMS needs Weight, which is not a feature; the author prints
accuracy and AUC on X_test), predictions are labels at the training part's class share
(20.10/5).

Data: the competition's training frame as check-data built it (E65), Label coded 1/0,
cached as <data_dir>/frame.parquet on first load.
"""

import os
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.feature_selection import mutual_info_classif
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from xgboost import XGBClassifier

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "balsingh2001/notebookcb6537470b"
COMPETITION = "higgs-boson"
TASK = "binary"
TARGET = "Label"
METRIC = "roc_auc"
MSS_COLUMNS = ("DER_mass_MMC", "DER_mass_transverse_met_lep", "DER_mass_vis")  # 20.10/4
SPLIT_SEED = kaggle.SPLIT_SEED
AUTHOR_SPLIT_SEED = 42
MISSING = -999.0

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))

BOOSTER = dict(
    n_estimators=2000, max_depth=10, learning_rate=0.01, subsample=0.8, colsample_bytree=0.8,
    reg_alpha=0.05, reg_lambda=1.0, n_jobs=N_JOBS,
)
XGB = dict(BOOSTER, min_child_weight=3, gamma=0.1, eval_metric="logloss", early_stopping_rounds=50)
LGBM = dict(BOOSTER, min_child_samples=20, verbose=-1)


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    frame[TARGET] = (frame[TARGET] == "s").astype(int)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def _missing_as_nan(X: Any) -> np.ndarray:
    # Row-major, as the author's arrays after his split: column means over a column-major
    # copy of the frame sum in another order and differ in the last bits (E71).
    X = np.ascontiguousarray(X, dtype=float)
    return np.where(X == MISSING, np.nan, X)


class MutualInfoOrder(BaseEstimator, TransformerMixin):
    """Cells 73–74: the k features with the highest mutual information, highest first."""

    def __init__(self, k: int = 30, random_state: int | None = None) -> None:
        self.k = k
        self.random_state = random_state

    def fit(self, X: Any, y: Any) -> "MutualInfoOrder":
        mutual_info = mutual_info_classif(X, y, random_state=self.random_state)
        self.order_ = (-mutual_info).argsort()[: self.k]
        return self

    def transform(self, X: Any) -> np.ndarray:
        return np.asarray(X)[:, self.order_]


class AuthorBlend(ClassifierMixin, BaseEstimator):
    """Cells 75–80 and 83: two boosters and a booster on PCA, stopping early on X_test."""

    def __init__(self, xgb: Any = None, lgbm: Any = None, pca: Any = None, pca_xgb: Any = None,
                 weights: tuple[float, float, float] = (0.4, 0.4, 0.2),
                 stopping_rounds: int = 50) -> None:
        self.xgb = xgb
        self.lgbm = lgbm
        self.pca = pca
        self.pca_xgb = pca_xgb
        self.weights = weights
        self.stopping_rounds = stopping_rounds

    def fit(self, X: Any, y: Any, stop: tuple[Any, Any] | None = None) -> "AuthorBlend":
        if stop is None:
            raise ValueError("the author's boosters stop early on X_test; pass stop=(X, y)")
        X_stop, y_stop = stop
        y, y_stop = np.asarray(y).astype(int), np.asarray(y_stop).astype(int)
        self.classes_ = np.unique(y)
        self.xgb_ = clone(self.xgb).fit(X, y, eval_set=[(X_stop, y_stop)], verbose=False)
        self.lgbm_ = clone(self.lgbm).fit(
            X, y, eval_set=[(X_stop, y_stop)],
            callbacks=[lgb.early_stopping(self.stopping_rounds, verbose=False)],
        )
        self.pca_ = clone(self.pca)
        X_pca = self.pca_.fit_transform(X)
        self.pca_xgb_ = clone(self.pca_xgb).fit(
            X_pca, y, eval_set=[(self.pca_.transform(X_stop), y_stop)], verbose=False
        )
        return self

    def predict_proba(self, X: Any) -> np.ndarray:
        w_xgb, w_lgbm, w_pca = self.weights
        positive = (
            self.xgb_.predict_proba(X)[:, 1] * w_xgb
            + self.lgbm_.predict_proba(np.asarray(X))[:, 1] * w_lgbm
            + self.pca_xgb_.predict_proba(self.pca_.transform(X))[:, 1] * w_pca
        )
        return np.column_stack([1 - positive, positive])

    def predict(self, X: Any) -> np.ndarray:
        return self.classes_[(self.predict_proba(X)[:, 1] >= 0.5).astype(int)]


def build_pipeline() -> Pipeline:
    columns = ColumnTransformer([("drop", "drop", ["EventId"])], remainder="passthrough",
                                verbose_feature_names_out=False)
    blend = AuthorBlend(
        xgb=XGBClassifier(**XGB, random_state=0),
        lgbm=lgb.LGBMClassifier(**LGBM, random_state=0),
        pca=PCA(n_components=0.99, random_state=0),
        pca_xgb=XGBClassifier(**XGB, random_state=0),
    )
    return Pipeline([
        ("columns", columns.set_output(transform="pandas")),
        ("missing_code", FunctionTransformer(_missing_as_nan)),
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
        ("select", MutualInfoOrder(k=30)),
        ("model", blend),
    ])


def author_rows(train: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Cell 71: X_train, on which everything is fitted, and X_test, the stopping set."""
    fit_rows, stop_rows = train_test_split(train, test_size=0.2, random_state=AUTHOR_SPLIT_SEED)
    return fit_rows, stop_rows


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    fit_rows, stop_rows = author_rows(frame.loc[~test])
    prepare, model = pipeline[:-1], pipeline.steps[-1][1]
    X_fit = prepare.fit_transform(fit_rows.drop(columns=[TARGET]), fit_rows[TARGET])
    X_stop = prepare.transform(stop_rows.drop(columns=[TARGET]))
    model.fit(X_fit, fit_rows[TARGET], stop=(X_stop, stop_rows[TARGET]))
    held = prepare.transform(frame.loc[test].drop(columns=[TARGET]))
    probabilities = model.predict_proba(held)[:, 1]
    metric = roc_auc_score(frame.loc[test, TARGET], probabilities)
    labels = kaggle.labels_at_share(probabilities, float(frame.loc[~test, TARGET].mean()))
    return RunResult(float(metric), frame.index[test].to_numpy(), np.asarray(labels))
