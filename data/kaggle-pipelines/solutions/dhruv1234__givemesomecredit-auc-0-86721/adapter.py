"""CES adapter: Kaggle kernel dhruv1234/givemesomecredit-auc-0-86721 (E70, 05.11.2026).

GiveMeSomeCredit: whether a borrower will be seriously delinquent within two years. The
notebook writes two submissions: result.csv of a GradientBoostingClassifier(250 trees)
(cell 38) and, last, submit.csv of whichever of six tuned models scores the best AUC on
the author's own 10 % validation split (cells 42–50, 55); the last one is carried over
(21.10/1). That selection is re-expressed as one estimator at the end of a scikit-learn
Pipeline; the notebook is not executed. Cell numbers are those of
givemesomecredit-auc-0-86721.ipynb.

  fill     — gaps in MonthlyIncome and NumberOfDependents take the median of the very
             table being filled (cell 9): the training part's median on the training
             rows, the holdout's own median on the holdout, as the author fills cs-test
             with its own median.
  features — total_past_due = 30-59 + 2·60-89 + 3·90-days counts, the three counts
             dropped (cell 14); "Unnamed: 0" dropped (cell 6).
  model    — train_test_split(test_size 0.1, stratify, random_state 1234) of the training
             rows (cell 35); RandomOverSampler(random_state 21) of the 90 % (cell 37);
             on the oversampled rows a GridSearchCV(cv=None) of each of
             LogisticRegression(), XGBClassifier(), GradientBoostingClassifier(),
             RandomForestClassifier(), AdaBoostClassifier() with empty grids and of
             DecisionTreeClassifier() over max_depth 3–7 (cells 42–48); the model with the
             highest ROC AUC (roc_curve + auc) on the 10 % split, the first on a tie,
             predicts (cells 50, 55). Its class therefore depends on the data and the seed.

A GridSearchCV with an empty grid has one candidate: its best_estimator_ is the refit of
the estimator on all rows, whatever its five CV fits give, so those five fits are not
repeated here (the decision tree's grid keeps its search, which picks max_depth by
accuracy). The author seeds the split (1234) and the oversampler (21), which stay fixed;
he leaves the forest, the boosting models and the tree unseeded (01.11 a: they take the
run's seed), and xgboost's library default seed 0 is replaced by the run's seed, so at
seed 0 xgboost runs as the author's did. LogisticRegression (lbfgs) uses no seed.

Not carried over: EDA, plots and printed tests (cells 2, 4, 7–8, 10–13, 16, 18, 20–33,
39, 51, 53–54), the 10-fold cross_val_score of the 250-tree boosting (cell 36) and
result.csv of that boosting (cell 38), the StackingClassifier whose score is only
printed (cell 52), and the Keras network fitted after the last submission (cells 56–57);
none of them feeds submit.csv.

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
ROC AUC, predictions are labels at the training part's class share (20.10/5).
"""

import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from imblearn.over_sampling import RandomOverSampler
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin, clone
from sklearn.ensemble import AdaBoostClassifier, GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import auc, roc_auc_score, roc_curve
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "dhruv1234/givemesomecredit-auc-0-86721"
COMPETITION = "GiveMeSomeCredit"
TASK = "binary"
TARGET = "SeriousDlqin2yrs"
METRIC = "roc_auc"
MSS_COLUMNS = (  # 20.10/4
    "RevolvingUtilizationOfUnsecuredLines",
    "NumberOfTimes90DaysLate",
    "NumberOfTime30-59DaysPastDueNotWorse",
)
SPLIT_SEED = kaggle.SPLIT_SEED
ID = "Unnamed: 0"
AUTHOR_SPLIT_SEED = 1234
AUTHOR_SAMPLER_SEED = 21
PAST_DUE = ["NumberOfTime30-59DaysPastDueNotWorse", "NumberOfTime60-89DaysPastDueNotWorse",
            "NumberOfTimes90DaysLate"]

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))


class OwnMedianFill(BaseEstimator, TransformerMixin):
    """Cell 9: gaps take the median of the very table being filled."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "OwnMedianFill":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = X.copy()
        for column in ("MonthlyIncome", "NumberOfDependents"):
            out[column] = out[column].fillna(out[column].median())
        return out


class TotalPastDue(BaseEstimator, TransformerMixin):
    """Cells 6 and 14."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "TotalPastDue":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = X.drop(columns=[ID], errors="ignore")
        out["total_past_due"] = out[PAST_DUE[0]] + (2 * out[PAST_DUE[1]]) + (3 * out[PAST_DUE[2]])
        return out.drop(columns=PAST_DUE)


class BestOfSix(ClassifierMixin, BaseEstimator):
    """Cells 35, 37, 42–50, 55: six tuned models, the best AUC on a 10 % split predicts."""

    def __init__(self, random_state: int = 0) -> None:
        self.random_state = random_state

    def _candidates(self) -> list[tuple[str, Any, dict[str, list[int]] | None]]:
        seed = self.random_state
        return [
            ("Logistic Regression", LogisticRegression(), None),
            ("XGBoost", XGBClassifier(random_state=seed, n_jobs=N_JOBS), None),
            ("GradientBoosting", GradientBoostingClassifier(random_state=seed), None),
            ("RandomForest", RandomForestClassifier(random_state=seed, n_jobs=N_JOBS), None),
            ("AdaBoost", AdaBoostClassifier(random_state=seed), None),
            ("DecisionTree", DecisionTreeClassifier(random_state=seed), {"max_depth": [3, 4, 5, 6, 7]}),
        ]

    def fit(self, X: pd.DataFrame, y: Any) -> "BestOfSix":
        xtrain, xtest, ytrain, ytest = train_test_split(X, y, test_size=0.1, stratify=y,
                                                        random_state=AUTHOR_SPLIT_SEED)
        xtrain, ytrain = RandomOverSampler(random_state=AUTHOR_SAMPLER_SEED).fit_resample(xtrain, ytrain)
        self.scores_: dict[str, float] = {}
        fitted = {}
        for name, estimator, grid in self._candidates():
            if grid is None:
                model = clone(estimator).fit(xtrain, ytrain)
            else:
                model = GridSearchCV(estimator, grid, cv=None).fit(xtrain, ytrain).best_estimator_
            fpr, tpr, _ = roc_curve(ytest, model.predict_proba(xtest)[:, 1], pos_label=1)
            self.scores_[name] = float(auc(fpr, tpr))
            fitted[name] = model
        best = max(self.scores_.values())
        self.best_name_ = next(name for name, score in self.scores_.items() if score == best)
        self.best_ = fitted[self.best_name_]
        self.classes_ = self.best_.classes_
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return self.best_.predict_proba(X)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.best_.predict(X)


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    return Pipeline([("fill", OwnMedianFill()), ("features", TotalPastDue()), ("model", BestOfSix())])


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
