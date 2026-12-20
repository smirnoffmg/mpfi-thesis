"""CES adapter: Kaggle kernel vermillionz/hyperopt-lgbmclassifier-86-roc-auc-simple-eda (E70, 06.11.2026).

GiveMeSomeCredit: whether a borrower will be seriously delinquent within two years. The
notebook's one submission (cell 51) is a LightGBM tuned by hyperopt; it is re-expressed
here as a scikit-learn Pipeline; the notebook is not executed. Cell numbers are those of
hyperopt-lgbmclassifier-86-roc-auc-simple-eda.ipynb.

  features — `author_features`, the author's table work, kept as written (cells 8–27):
             training rows without NumberOfDependents dropped (cell 8); training and test
             rows appended (cell 10); AgeGroup = age cut at 20/60/80/120 (right-open),
             coded Adult 0, Young Senior 1, Senior 2 (cell 15); gaps in MonthlyIncome
             and NumberOfDependents take the median over training and test rows together
             (cell 17); the table split back after the training rows (cell 19, where the
             author typed 146076, the count on the full Kaggle train; on our smaller part
             that position put the whole holdout into training with no target, so both
             here and in the E71 original it is the count of training rows, 02.11 e);
             gaps of the training rows' AgeGroup take its median (cell 27); "Unnamed: 0",
             age and the target dropped (cells 28, 51). AgeGroup stays a pandas category
             (codes 0, 1, 2), which LightGBM takes as a categorical feature. Like the
             author's append, it sees every row at once.
  split    — train_test_split(test_size 0.2, random_state 42) of the training rows
             (cell 31); the final model is fitted on the 80 % (cell 48), the other 20 %
             only feed the author's printed and plotted scores.
  model    — `HyperoptLGBM`: hyperopt TPE, 20 evaluations (cell 47), over n_estimators
             10–4000 step 10, learning_rate 1e-5–0.03, max_depth 3–7, subsample and
             colsample_bytree 0.60–0.95, reg_lambda 1–20 (cell 46); each evaluation is
             the mean ROC AUC of an LGBMClassifier with those settings over
             StratifiedKFold(5) without shuffling; the best settings are refitted as
             LGBMClassifier(random_state=seed) on all rows the model is given (cell 48),
             which predicts the probabilities of the submission (cell 51).

Seeds (offset mapping): the author seeds the search with 1 and the final model with 0
and leaves the cross-validated models on LightGBM's default subseeds (data 1, feature
fraction 2, bagging 3, drop 4, objective 5, extra 6). Run seed s gives the search 1 + s,
the final model s and the cross-validated models default + s, so seed 0 is the author's
run. subsample without subsample_freq draws no bags, as in the author's LightGBM.

Behaviour on today's libraries (20.10/7), the same as the E71 check gives the original:
`fillna(..., inplace=True)` on a column is a no-op under pandas 3 copy-on-write, so the
fills are assignments; pandas 3 refuses `replace` that adds categories, so the AgeGroup
labels are renamed with `cat.rename_categories`, and has no median of a category, so the
AgeGroup median is taken of the codes as numbers (05.11 t); hyperopt takes a numpy
Generator as rstate. Threads: the cross-validation runs CES_N_JOBS folds at once, each LightGBM on one
thread; the final model on CES_N_JOBS threads (the author: all cores for both).

Not carried over: EDA and plots (cells 3–6, 9, 11–13, 16, 20–25, 30, 38, 40, 44, 50),
SMOTE (cells 33–34; the author drops it, cell 35), the random forest and the RFECV
selection (cells 37, 39, 41–43), which feed only printed scores and plots, and the
scores on the author's 20 % (cells 39, 49).

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
ROC AUC, predictions are labels at the training part's class share (20.10/5).
"""

import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from hyperopt import fmin, hp, tpe
from lightgbm import LGBMClassifier
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "vermillionz/hyperopt-lgbmclassifier-86-roc-auc-simple-eda"
COMPETITION = "GiveMeSomeCredit"
TASK = "binary"
TARGET = "SeriousDlqin2yrs"
METRIC = "roc_auc"
MSS_COLUMNS = (  # 20.10/4
    "RevolvingUtilizationOfUnsecuredLines",
    "NumberOfTimes90DaysLate",
    "NumberOfTime30-59DaysPastDueNotWorse",
)
# The search's budget and folds; the boosters are built in fit, out of reach.
MODEL_PARAMS = ("max_evals", "n_splits")
SPLIT_SEED = kaggle.SPLIT_SEED
ID = "Unnamed: 0"
AUTHOR_SPLIT_SEED = 42
SEARCH_SEED = 1
# LightGBM's default subseeds, which the author's cross-validated models keep.
SUBSEEDS = {"data_random_seed": 1, "feature_fraction_seed": 2, "bagging_seed": 3,
            "drop_seed": 4, "objective_seed": 5, "extra_seed": 6}

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))

SPACE = {
    "n_estimators": hp.quniform("n_estimators", 10, 4000, 10),
    "learning_rate": hp.uniform("learning_rate", 0.00001, 0.03),
    "max_depth": hp.quniform("max_depth", 3, 7, 1),
    "subsample": hp.uniform("subsample", 0.60, 0.95),
    "colsample_bytree": hp.uniform("colsample_bytree", 0.60, 0.95),
    "reg_lambda": hp.uniform("reg_lambda", 1, 20),
}


def _settings(params: dict[str, Any]) -> dict[str, Any]:
    return {
        "n_estimators": int(params["n_estimators"]),
        "learning_rate": params["learning_rate"],
        "max_depth": int(params["max_depth"]),
        "subsample": params["subsample"],
        "colsample_bytree": params["colsample_bytree"],
        "reg_lambda": params["reg_lambda"],
    }


class HyperoptLGBM(ClassifierMixin, BaseEstimator):
    """Cells 46–48: the TPE search over 5-fold ROC AUC, then the best settings refitted."""

    def __init__(self, max_evals: int = 20, n_splits: int = 5, random_state: int = 0) -> None:
        self.max_evals = max_evals
        self.n_splits = n_splits
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y: Any) -> "HyperoptLGBM":
        s = self.random_state
        subseeds = {k: v + s for k, v in SUBSEEDS.items()}

        def objective(params: dict[str, Any]) -> float:
            lgbm = LGBMClassifier(**_settings(params), **subseeds, n_jobs=1)
            cv = StratifiedKFold(self.n_splits)
            score = cross_val_score(lgbm, X, y, scoring="roc_auc", cv=cv, n_jobs=N_JOBS).mean()
            return -score

        best = fmin(fn=objective, space=SPACE, max_evals=self.max_evals,
                    rstate=np.random.default_rng(SEARCH_SEED + s), algo=tpe.suggest,
                    show_progressbar=False)
        self.best_ = best
        self.model_ = LGBMClassifier(
            random_state=s,
            n_estimators=int(best["n_estimators"]),
            colsample_bytree=best["colsample_bytree"],
            learning_rate=best["learning_rate"],
            max_depth=int(best["max_depth"]),
            subsample=best["subsample"],
            reg_lambda=best["reg_lambda"],
            n_jobs=N_JOBS,
        )
        self.model_.fit(X, y)
        self.classes_ = self.model_.classes_
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return self.model_.predict_proba(X)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.model_.predict(X)


def author_features(train: pd.DataFrame, test: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """Cells 8–28 and 51 on the training rows and the rows to predict, together."""
    train = train.dropna(subset=["NumberOfDependents"])
    append = pd.concat([train, test])
    append["AgeGroup"] = pd.cut(append["age"], bins=[20, 60, 80, 120],
                                labels=["Adult", "Young Senior", "Senior"], right=False)
    append["AgeGroup"] = append["AgeGroup"].cat.rename_categories({"Adult": 0, "Young Senior": 1, "Senior": 2})
    append["MonthlyIncome"] = append["MonthlyIncome"].fillna(append["MonthlyIncome"].median())
    append["NumberOfDependents"] = append["NumberOfDependents"].fillna(append["NumberOfDependents"].median())
    first = len(train)
    train, test = append[0:first], append[first:]
    train = train.assign(AgeGroup=train["AgeGroup"].fillna(train["AgeGroup"].astype(float).median()))
    dropped = [ID, "age", TARGET]
    return train.drop(columns=dropped), train[TARGET], test.drop(columns=dropped)


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    return Pipeline([("model", HyperoptLGBM())])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    X, y, held = author_features(frame.loc[~test], frame.loc[test].drop(columns=[TARGET]))
    x_train, _, y_train, _ = train_test_split(X, y, test_size=0.20, random_state=AUTHOR_SPLIT_SEED)
    pipeline.fit(x_train, y_train)
    probabilities = pipeline.predict_proba(held)[:, 1]
    metric = roc_auc_score(frame.loc[test, TARGET], probabilities)
    labels = kaggle.labels_at_share(probabilities, float(frame.loc[~test, TARGET].mean()))
    return RunResult(float(metric), frame.index[test].to_numpy(), labels)
