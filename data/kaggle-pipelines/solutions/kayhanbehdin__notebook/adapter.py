"""CES adapter: Kaggle kernel kayhanbehdin/notebook (E70, 01.11.2026).

prudential-life-insurance-assessment: the risk class of a life insurance applicant. The
notebook writes one submission (cell 19): the argmax of the averaged class probabilities
of three grid-searched models, refitted in cell 18; that vote is carried over. Cell
numbers are those of notebook.ipynb; the notebook is not executed.

  columns — over training and test rows together, as the author concatenates them
            (cells 2–4): every column with fewer non-missing values than 40 % of the
            rows goes (dropna(thresh=0.4·n), cell 3 — the comment says "greater than
            40 percent null", the call drops above 60 %; the call is kept), then
            Product_Info_2 (cell 3); Id is the author's index (cell 1), not a feature.
  fill    — gaps with the mean of the rows given: the training rows with their own
            means, the test rows with theirs (cell 5).
  model   — AuthorVote (cells 6, 11, 13, 15, 17–19): the author's train_test_split
            (test_size .25, random_state 1, cell 6) keeps 75 % of the training rows;
            on them three GridSearchCV (5-fold, f1_macro) choose
              LogisticRegression(liblinear, max_iter 1000, random_state 0) over
                C ∈ arange(0.001, 1, 0.15) × penalty {l2, l1} (cell 11),
              DecisionTreeClassifier(random_state 42) over max_depth 3–9 ×
                criterion {gini, entropy} (cell 13),
              XGBClassifier(random_state 42, eval_metric logloss) over
                n_estimators {100, 200} × max_depth 2–5 (cell 15);
            the three chosen models are refitted on the 75 % that a stratified
            train_test_split(train_size .75, random_state 6) keeps of those rows
            (cells 17–18), and the class is the argmax of the sum of their
            probabilities / 3, plus one (cell 19). The searches are part of the
            model, as in nehabhandari1/forest-prediction-final: the submission takes
            whatever they choose.

Seeds: the author's five seeds (splits 1 and 6, logistic regression 0, tree and XGBoost
42) are the model seed s as s+1, s+6, s, s+42, s+42, so the author's run is s = 0. The
`random.seed` calls of cells 11–15 seed Python's generator, which nothing here draws on.

Behaviour on today's libraries (20.10/7), the same as the E71 check gives the original:
scikit-learn 1.9 refuses liblinear for more than two classes, which older versions fitted
one-vs-rest; LiblinearOvR fits the same one-vs-rest models and normalises their
probabilities as old LogisticRegression did. xgboost 2+ dropped use_label_encoder=True
and wants labels 0..7; LabelEncodedXGB encodes the classes and decodes its predictions,
as that option did. eval_metric has no evaluation set to act on. pandas 2+ refuses
dropna with both thresh and how; older pandas let thresh decide and ignored how='all',
so the call keeps thresh alone.

Not carried over: imports of shap, lime, mlxtend, missingno and the plots (cells 0–1),
the class counts and shapes printed (cells 1–6), the untuned logistic regression, tree
and XGBoost (cells 8–10) and the scores of the searched ones on the author's 25 %
(cells 7, 12, 14, 16, and the printing in cells 17–18), which the submission does not
use; the submission file (cells 19–20).

MODEL_PARAMS: the estimators are built inside the vote; PPS moves the settings the
author fixed by hand, the logistic regression's max_iter and the searches' folds.

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
quadratic weighted kappa (the competition's), predictions are the classes.
"""

import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import cohen_kappa_score
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "kayhanbehdin/notebook"
COMPETITION = "prudential-life-insurance-assessment"
TASK = "ordinal"
TARGET = "Response"
METRIC = "quadratic_kappa"
MSS_COLUMNS = ("BMI", "Wt", "Medical_History_15")  # 20.10/4
MODEL_PARAMS = ("max_iter", "cv")
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))
LOG_GRID = {'C': np.arange(0.001, 1, 0.15), 'penalty': ['l2', 'l1'], 'solver': ['liblinear']}
CART_GRID = {"max_depth": np.arange(3, 10, 1), "criterion": ['gini', 'entropy']}
XGB_GRID = {'n_estimators': [100, 200], 'max_depth': np.arange(2, 6, 1)}


class LiblinearOvR(LogisticRegression):
    """LogisticRegression as scikit-learn < 1.8 fitted liblinear on many classes: one-vs-rest."""

    def fit(self, X: Any, y: Any, sample_weight: Any = None) -> "LiblinearOvR":
        if self.solver != "liblinear" or len(np.unique(y)) < 3:
            self.ovr_ = None
            return super().fit(X, y, sample_weight)
        self.ovr_ = OneVsRestClassifier(LogisticRegression(**self.get_params())).fit(X, y)
        self.classes_ = self.ovr_.classes_
        return self

    def decision_function(self, X: Any) -> np.ndarray:
        return super().decision_function(X) if self.ovr_ is None else self.ovr_.decision_function(X)

    def predict_proba(self, X: Any) -> np.ndarray:
        return super().predict_proba(X) if self.ovr_ is None else self.ovr_.predict_proba(X)

    def predict(self, X: Any) -> np.ndarray:
        return super().predict(X) if self.ovr_ is None else self.ovr_.predict(X)


class LabelEncodedXGB(xgb.XGBClassifier):
    """XGBClassifier(use_label_encoder=True) of xgboost < 2: any class labels in, the same out."""

    def fit(self, X: Any, y: Any, **kwargs: Any) -> "LabelEncodedXGB":
        self.label_encoder_ = LabelEncoder().fit(y)
        super().fit(X, self.label_encoder_.transform(y), **kwargs)
        return self

    def predict(self, X: Any, **kwargs: Any) -> np.ndarray:
        return self.label_encoder_.inverse_transform(super().predict(X, **kwargs))


class AuthorColumns(BaseEstimator, TransformerMixin):
    """Cell 3: columns with fewer non-missing values than 40 % of the fitted rows go, and Product_Info_2."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorColumns":
        df = X.drop(columns=["Id"], errors="ignore")
        kept = df.dropna(thresh=df.shape[0] * 0.4, axis=1)
        self.columns_ = [c for c in kept.columns if c != 'Product_Info_2']
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return X[self.columns_]


class OwnMeanFill(BaseEstimator, TransformerMixin):
    """Cell 5: gaps take the mean of whatever rows are being filled."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "OwnMeanFill":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return X.fillna(X.mean())


class AuthorVote(ClassifierMixin, BaseEstimator):
    """Cells 6, 11–19: three searched models refitted on the author's nested 75 % and averaged."""

    def __init__(self, max_iter: int = 1000, cv: int = 5, random_state: int = 0) -> None:
        self.max_iter = max_iter
        self.cv = cv
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y: Any) -> "AuthorVote":
        s = self.random_state
        X_train, _, y_train, _ = train_test_split(X, y, test_size=0.25, random_state=s + 1)
        searches = {
            'logreg': GridSearchCV(LiblinearOvR(random_state=s, max_iter=self.max_iter, solver='sag'),
                                   param_grid=LOG_GRID, scoring='f1_macro', cv=self.cv),
            'cart': GridSearchCV(DecisionTreeClassifier(random_state=s + 42),
                                 param_grid=CART_GRID, scoring='f1_macro', cv=self.cv),
            'xgb': GridSearchCV(LabelEncodedXGB(random_state=s + 42, eval_metric='logloss', n_jobs=N_JOBS),
                                param_grid=XGB_GRID, scoring='f1_macro', cv=self.cv),
        }
        X_fit, _, y_fit, _ = train_test_split(X_train, y_train, train_size=0.75,
                                              random_state=s + 6, stratify=y_train)
        self.models_ = {}
        for key, search in searches.items():
            search.fit(X_train, y_train)
            self.models_[key] = search.best_estimator_.fit(X_fit, y_fit)
        self.classes_ = np.unique(y)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        prob = np.zeros((X.shape[0], len(self.classes_)))
        for model in self.models_.values():
            prob = prob + model.predict_proba(X) / 3
        return prob

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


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
        ("columns", AuthorColumns()),
        ("fill", OwnMeanFill()),
        ("model", AuthorVote()),
    ])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    train, held = frame.loc[~test], frame.loc[test]
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    names = [name for name, _ in pipeline.steps]
    cut = names.index("columns") + 1 if "columns" in names else 0
    joint, fitted = pipeline[:cut], pipeline[cut:]
    features = pd.concat([train, held]).drop(columns=[TARGET])
    if cut:
        joint.fit(features)
        features = joint.transform(features)
    fitted.fit(features.iloc[:len(train)], train[TARGET].to_numpy())
    predicted = fitted.predict(features.iloc[len(train):])
    metric = cohen_kappa_score(held[TARGET], predicted, weights="quadratic")
    return RunResult(float(metric), held.index.to_numpy(), predicted)
