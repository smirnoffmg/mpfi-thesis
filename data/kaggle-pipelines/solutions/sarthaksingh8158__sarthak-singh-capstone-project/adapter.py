"""CES adapter: Kaggle kernel sarthaksingh8158/sarthak-singh-capstone-project (E70, 06.11.2026).

GiveMeSomeCredit: whether a borrower will be seriously delinquent within two years. The
notebook tunes five models, picks the one with the best accuracy and submits its
probabilities. Re-expressed as an imblearn Pipeline; the notebook is not executed. Cell
numbers are those of sarthak-singh-capstone-project.ipynb.

  undersample — the training rows of class 0 sampled with frac 0.06684, then every row of
                class 1 appended (cell 16); the author does not seed the sample, here it
                takes the run's model seed (01.11 a).
  clip        — each of the ten features clipped to mean ± 2 std of the undersampled rows
                (cells 20–21, the two .loc lines of cell 24); limits are taken before any
                clipping, training rows only — the author never clips the test file.
  impute      — SimpleImputer(median) fitted on the clipped rows (cell 34).
  scale       — MinMaxScaler fitted on the clipped rows (cell 37); the author fits it before
                imputing, the median lies within each column's range, so min and max agree.
  model       — cell 41: a 70/30 train_test_split (unseeded by the author; here the model
                seed), on the 70 % a GridSearchCV(cv=5, accuracy) for LogisticRegression
                (C × penalty), RandomForestClassifier (n_estimators × max_depth ×
                min_samples_split × min_samples_leaf), DecisionTreeClassifier, GaussianNB and
                XGBClassifier (learning_rate × n_estimators × max_depth), each best estimator
                scored by accuracy of cross_val_predict(cv=5) on the 30 %; the model with the
                highest accuracy (first on ties) is refitted with its best parameters on all
                undersampled rows and predicts the test (cells 41, 46).
  submission  — 1 − the first column of predict_proba (cell 50), i.e. the probability of
                class 1 as the author writes it.

Forest, tree and XGBoost take the run's model seed (forest and tree are unseeded by the
author, 01.11 a; XGBoost's library default seed 0 is replaced by the run seed); the
logistic regression (lbfgs) and Gaussian NB have no randomness. Forest and XGBoost fit
on CES_N_JOBS threads.

Not carried over: printing and EDA (cells 7–15, 29, 35–39, 43–44, 47), the test limits
(cell 22, only displayed), plots and correlations (cells 24 plotting lines, 26, 28, 54),
precision, recall and F1 of cell 41 (printed only), and cell 52, which refits every model
on the 70 % after the submission is written, for confusion matrices only.

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
ROC AUC, predictions are labels at the training part's class share (20.10/5).
"""

import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from imblearn.pipeline import Pipeline
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, cross_val_predict, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import MinMaxScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "sarthaksingh8158/sarthak-singh-capstone-project"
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

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))
INPUT_COLS = [
    'RevolvingUtilizationOfUnsecuredLines', 'age',
    'NumberOfTime30-59DaysPastDueNotWorse', 'DebtRatio', 'MonthlyIncome',
    'NumberOfOpenCreditLinesAndLoans', 'NumberOfTimes90DaysLate',
    'NumberRealEstateLoansOrLines', 'NumberOfTime60-89DaysPastDueNotWorse',
    'NumberOfDependents',
]


class Undersample(BaseEstimator):
    """Cell 16: a fraction of class 0, sampled, then every row of class 1."""

    def __init__(self, frac: float = 0.06684, random_state: int = 0) -> None:
        self.frac = frac
        self.random_state = random_state

    def fit_resample(self, X: pd.DataFrame, y: Any) -> tuple[pd.DataFrame, pd.Series]:
        y = pd.Series(np.asarray(y), index=X.index)
        negatives = X[(y == 0).to_numpy()].sample(frac=self.frac, random_state=self.random_state)
        rows = negatives.index.append(X.index[(y == 1).to_numpy()])
        return X.loc[rows], y.loc[rows]


class TwoSigmaClip(BaseEstimator):
    """Cells 20–21, 24: training rows clipped to mean ± 2 std, limits taken before clipping."""

    def fit_resample(self, X: pd.DataFrame, y: Any) -> tuple[pd.DataFrame, Any]:
        X = X.astype(float)
        limits = [(c, X[c].mean() + 2 * X[c].std(), X[c].mean() - 2 * X[c].std()) for c in INPUT_COLS]
        for column, upper, lower in limits:
            X.loc[X[column] < lower, column] = lower
            X.loc[X[column] > upper, column] = upper
        return X, y


def _models(random_state: int) -> dict[str, tuple[Any, dict[str, list[Any]]]]:
    return {
        'Logistic Regression': (LogisticRegression(), {'C': [0.001, 0.01, 0.1, 1, 10, 100],
                                                       'penalty': ['l1', 'l2']}),
        'Random Forest': (RandomForestClassifier(random_state=random_state, n_jobs=N_JOBS),
                          {'n_estimators': [50, 100, 200], 'max_depth': [None, 10, 20, 30],
                           'min_samples_split': [2, 5, 10], 'min_samples_leaf': [1, 2, 4]}),
        'Decision Tree': (DecisionTreeClassifier(random_state=random_state), {}),
        'Naive Bayes': (GaussianNB(), {}),
        'XGBoost': (XGBClassifier(random_state=random_state, n_jobs=N_JOBS),
                    {'learning_rate': [0.01, 0.1, 0.2], 'n_estimators': [100, 200, 300],
                     'max_depth': [3, 5, 7]}),
    }


class BestOfFive(ClassifierMixin, BaseEstimator):
    """Cell 41: grid search per model on 70 %, accuracy of cross_val_predict on 30 %, best refitted."""

    def __init__(self, random_state: int = 0) -> None:
        self.random_state = random_state

    def fit(self, X: Any, y: Any) -> "BestOfFive":
        X = pd.DataFrame(np.asarray(X), columns=INPUT_COLS)
        y = pd.Series(np.asarray(y))
        self.classes_ = np.unique(y)
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.30,
                                                            random_state=self.random_state)
        models = _models(self.random_state)
        self.results_ = []
        for name, (model, params) in models.items():
            search = GridSearchCV(model, params, cv=5).fit(X_train, y_train)
            y_pred_cv = cross_val_predict(search.best_estimator_, X_test, y_test, cv=5)
            self.results_.append((name, search.best_params_, accuracy_score(y_test, y_pred_cv)))
        accuracies = pd.Series([a for _, _, a in self.results_])
        self.best_name_, best_params, _ = self.results_[int(accuracies.idxmax())]
        self.model_ = models[self.best_name_][0].set_params(**best_params).fit(X, y)
        return self

    def predict_proba(self, X: Any) -> np.ndarray:
        return self.model_.predict_proba(pd.DataFrame(np.asarray(X), columns=INPUT_COLS))

    def predict(self, X: Any) -> np.ndarray:
        return self.model_.predict(pd.DataFrame(np.asarray(X), columns=INPUT_COLS))


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    return Pipeline([
        ("undersample", Undersample()),
        ("clip", TwoSigmaClip()),
        ("impute", SimpleImputer(strategy='median')),
        ("scale", MinMaxScaler()),
        ("model", BestOfFive()),
    ])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    pipeline.fit(frame.loc[~test, INPUT_COLS], frame.loc[~test, TARGET])
    # Cell 50: the submission is 1 - the first column of predict_proba.
    probabilities = 1 - pipeline.predict_proba(frame.loc[test, INPUT_COLS])[:, 0]
    metric = roc_auc_score(frame.loc[test, TARGET], probabilities)
    labels = kaggle.labels_at_share(probabilities, float(frame.loc[~test, TARGET].mean()))
    return RunResult(float(metric), frame.index[test].to_numpy(), labels)
