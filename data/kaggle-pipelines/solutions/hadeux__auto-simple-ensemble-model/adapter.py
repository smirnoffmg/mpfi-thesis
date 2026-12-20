"""CES adapter: Kaggle kernel hadeux/auto-simple-ensemble-model (E70, 01.11.2026).

home-credit-default-risk: whether a client will have payment difficulties. The
notebook's model re-expressed as a scikit-learn Pipeline; the notebook is not executed.
Cell numbers are those of auto-simple-ensemble-model.ipynb. The author uses
application_train alone (cell 6 says so), which is the competition's frame.

  The three preparation steps treat the training part and the holdout apart, each
  by its own statistics, as the author treats train and test (cells 15, 16, 19): like
  skooch/xgboost, they run over every row at once, the training part first and the
  holdout after (`first_part` rows). This is the author's behaviour, not a leak of the
  target; it means a disturbance of the holdout also moves the holdout's own quartiles
  and medians.

  clip     — every numeric column clipped to [Q1 − 1.5·IQR, Q3 + 1.5·IQR] of its own
             quartiles in its part (cells 12, 14, 15). Binary flags with Q1 = Q3
             become constants; kept, as the author's code does it.
  impute   — gaps of numeric columns filled with the part's median after clipping
             (cell 16); text gaps stay and give all-zero one-hot rows.
  onehot   — pd.get_dummies of the text columns of each part, then only the columns
             both parts have, in the training part's order (cells 19–22);
             SK_ID_CURR dropped (cell 24, drop_col; cell 39).
  model    — FitOnSplit: the author's 90/10 split of the training rows
             (train_test_split, test_size 0.1, random_state 777; cell 24); the vote is
             fitted on the 90 % and the 10 % is used by nothing that reaches the
             prediction. The vote is VotingClassifier(voting='soft') of
             XGBClassifier (binary:logistic, gbtree, max_depth 6, learning_rate 0.01,
             10000 trees, min_child_weight 35, subsample 0.7, alpha 0.25, seed 23;
             cell 32) and LGBMClassifier (binary, 10000 trees, learning_rate 0.02,
             num_leaves 34, colsample_bytree 0.9497036, subsample 0.8715623,
             max_depth 8, reg_alpha 0.041545473, reg_lambda 0.0735294,
             min_split_gain 0.0222415, min_child_weight 39.3259775, random_state 42;
             cell 25), cell 40. VotingClassifier refits clones of the two, so the early
             stopping of cells 26 and 33 (a fit argument in the author's libraries) does
             not reach the vote: each member grows all 10000 trees.

Seeds: model_seed 0 is the author's (LightGBM 42, XGBoost 23); model_seed s gives
42 + s and 23 + s. The 90/10 split is the author's evaluation split and stays at 777.

Not carried over: EDA and plots (cells 17, 18, 23, 27, 31, 35, 38, 43), the
early-stopped single models and their importances, ROC curves and threshold search
(cells 26, 28–30, 33, 34, 36, 37, 39, 41, 42 — the thresholds are not used by the
submission, which takes the vote's probability), the unused detect_outliers (cell 13),
the submission file (cell 44).

Behaviour on today's libraries (20.10/7), the same as the E71 check gives the
original: integer columns become float before clipping (pandas 3 refuses a float
limit in an int column; the author's pandas upcast it), dummies are uint8 as the
author's pandas made them. XGBoost runs tree_method 'hist' instead of 'gpu_hist'
(no GPU; xgboost 3 has no gpu_hist). LightGBM's `silent=-1` is dropped (LightGBM 4
has no such parameter). Threads: CES_N_JOBS.

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
ROC AUC, predictions are labels at the training part's class share (20.10/5).

Data: the competition's training frame as check-data built it (E65), cached as
<data_dir>/frame.parquet on first load.
"""

import os
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin, clone
from sklearn.ensemble import VotingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "hadeux/auto-simple-ensemble-model"
COMPETITION = "home-credit-default-risk"
TASK = "binary"
TARGET = "TARGET"
METRIC = "roc_auc"
MSS_COLUMNS = ("DAYS_BIRTH", "DAYS_ID_PUBLISH", "DAYS_EMPLOYED")  # 20.10/4
MODEL_PARAMS = ("model__estimator__lgbm__max_depth", "model__estimator__xgb__max_depth")
SPLIT_SEED = kaggle.SPLIT_SEED
KEY = "SK_ID_CURR"
LGBM_SEED = 42
XGB_SEED = 23

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def _numeric(X: pd.DataFrame) -> list[str]:
    return [c for c in X.columns if pd.api.types.is_numeric_dtype(X[c])]


class _ByPart(BaseEstimator, TransformerMixin):
    """The author processes train and test apart (cells 15, 16, 19): rows up to
    `first_part` are the training part, the rest the holdout; 0 means one part."""

    def __init__(self, first_part: int = 0) -> None:
        self.first_part = first_part

    def fit(self, X: pd.DataFrame, y: Any = None) -> "_ByPart":
        return self

    def _parts(self, X: pd.DataFrame) -> list[pd.DataFrame]:
        cut = self.first_part or len(X)
        return [X.iloc[:cut], X.iloc[cut:]] if cut < len(X) else [X]

    def _one(self, part: pd.DataFrame) -> pd.DataFrame:
        raise NotImplementedError

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return pd.concat([self._one(part) for part in self._parts(X)])


class ClipOutliers(_ByPart):
    def _one(self, part: pd.DataFrame) -> pd.DataFrame:
        out = part.copy()
        for column in _numeric(part):
            q1, q3 = part[column].quantile(0.25), part[column].quantile(0.75)
            step = 1.5 * (q3 - q1)
            out[column] = out[column].astype(float).clip(q1 - step, q3 + step)
        return out


class MedianFill(_ByPart):
    def _one(self, part: pd.DataFrame) -> pd.DataFrame:
        return part.fillna({c: part[c].median() for c in _numeric(part)})


class OneHot(_ByPart):
    """get_dummies of each part, then only the columns both parts have (cells 19–22)."""

    def _one(self, part: pd.DataFrame) -> pd.DataFrame:
        part = part.drop(columns=[KEY], errors="ignore")
        text = [c for c in part.columns if not pd.api.types.is_numeric_dtype(part[c])]
        return pd.get_dummies(part, columns=text, dtype=np.uint8)

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        parts = [self._one(part) for part in self._parts(X)]
        shared = [c for c in parts[0].columns if all(c in p.columns for p in parts)]
        return pd.concat([p[shared] for p in parts])


class FitOnSplit(ClassifierMixin, BaseEstimator):
    """The author's cell 24: the model sees only the 90 % left by a 10 % validation split."""

    def __init__(self, estimator: Any = None, test_size: float = 0.1, split_seed: int = 777) -> None:
        self.estimator = estimator
        self.test_size = test_size
        self.split_seed = split_seed

    def fit(self, X: pd.DataFrame, y: Any) -> "FitOnSplit":
        # A bare matrix, as the author's .values: LightGBM 4 refuses JSON characters
        # in feature names, which the one-hot columns carry.
        X_fit, _, y_fit, _ = train_test_split(
            np.asarray(X, dtype=float), np.asarray(y),
            test_size=self.test_size, random_state=self.split_seed,
        )
        self.estimator_ = clone(self.estimator).fit(X_fit, y_fit)
        self.classes_ = self.estimator_.classes_
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return self.estimator_.predict_proba(np.asarray(X, dtype=float))

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.estimator_.predict(np.asarray(X, dtype=float))


def build_pipeline() -> Pipeline:
    vote = VotingClassifier(
        estimators=[
            ("xgb", xgb.XGBClassifier(
                max_depth=6, learning_rate=0.01, n_estimators=10000,
                objective="binary:logistic", tree_method="hist", booster="gbtree",
                random_state=XGB_SEED, min_child_weight=35, subsample=0.7, reg_alpha=0.25,
                n_jobs=N_JOBS,
            )),
            ("lgbm", lgb.LGBMClassifier(
                objective="binary", n_jobs=N_JOBS, n_estimators=10000, learning_rate=0.02,
                num_leaves=34, colsample_bytree=0.9497036, subsample=0.8715623, max_depth=8,
                reg_alpha=0.041545473, reg_lambda=0.0735294, min_split_gain=0.0222415,
                min_child_weight=39.3259775, random_state=LGBM_SEED, verbose=-1,
            )),
        ],
        voting="soft",
    )
    return Pipeline([
        ("clip", ClipOutliers()),
        ("impute", MedianFill()),
        ("onehot", OneHot()),
        ("model", FitOnSplit(vote)),
    ])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    train, held = frame.loc[~test], frame.loc[test]
    pipeline = pipeline.set_params(
        model__estimator__lgbm__random_state=LGBM_SEED + model_seed,
        model__estimator__xgb__random_state=XGB_SEED + model_seed,
        **{f"{name}__first_part": len(train) for name in ("clip", "impute", "onehot")},
    )
    prepare, model = pipeline[:-1], pipeline.steps[-1][1]
    features = prepare.fit_transform(pd.concat([train, held]).drop(columns=[TARGET]))
    model.fit(features.iloc[:len(train)], train[TARGET])
    probabilities = model.predict_proba(features.iloc[len(train):])[:, 1]
    metric = roc_auc_score(held[TARGET], probabilities)
    labels = kaggle.labels_at_share(probabilities, float(train[TARGET].mean()))
    return RunResult(float(metric), held.index.to_numpy(), labels)
