"""CES adapter: Kaggle kernel funxexcel/don-t-get-kicked-pipeline-improved (E70, 05.11.2026).

DontGetKicked: whether a car bought at auction is a bad buy. The notebook's model
re-expressed as a scikit-learn Pipeline; the notebook is not executed. Cell numbers are
those of don-t-get-kicked-pipeline-improved.ipynb.

  means   — six columns: the mean MMRAcquisitionAuctionAveragePrice by Make, Model,
            Trim, SubModel, Color and Transmission (cells 10–11). The author computes them
            on the training table and on the test table each by its own groups, so the
            step has no fitted state: the training part gets the means of the training
            part, the holdout the means of the holdout (kept as written).
  split   — RefId and the target dropped (cell 13); numeric columns are those of kind i/f,
            the rest categorical (cell 16); train_test_split(test_size 0.3, random_state 0)
            of the training part (cell 19): the model is fitted on the 70 %, the 30 % only
            feeds the printed scores (cells 31–35).
  model   — RandomizedSearchCV(n_iter 5, cv 3, scoring f1) (cell 27) over a Pipeline of
            ColumnTransformer [KNNImputer(2) + MinMaxScaler on numeric columns;
            SimpleImputer('missing') + OneHotEncoder(handle_unknown ignore) on categorical],
            VarianceThreshold, SelectKBest(f_classif, k 50) and RandomForestClassifier
            (cells 21–23); grid: n_estimators 50 values 100..1000, max_features, max_depth
            2/4/6/8 (cells 25–26); refitted on the 70 % with the best candidate (cell 28).
            max_features 'auto' is no longer accepted by scikit-learn (removed in 1.3; for a
            classifier it meant 'sqrt', the default since 1.1), so the grid holds 'sqrt'
            twice: the same grid size, so the search draws the same candidates (20.10/7).

The search and the forest are unseeded in the notebook; here both take the model seed
(01.11 a). The search runs on CES_N_JOBS processes (the author's n_jobs=-1); the forest
keeps the author's n_jobs (one thread).

The author submits labels at a hand-typed threshold of 0.09 on predict_proba (cell 39);
the competition scores a ranking (Gini), so the adapter returns the probabilities
(cell 37) for the metric and labels at the training part's class share (20.10/5).
Not carried over: train.head() and printed lists (cells 5, 17, 18, 29), the printed F1 and
Gini on the author's own split (cells 31–35), the 0.09 threshold and the file write
(cells 38–40).

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
ROC AUC on the probabilities, predictions are labels at the training part's class share.
"""

import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.compose import make_column_transformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, VarianceThreshold, f_classif
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import RandomizedSearchCV, train_test_split
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "funxexcel/don-t-get-kicked-pipeline-improved"
COMPETITION = "DontGetKicked"
TASK = "binary"
TARGET = "IsBadBuy"
METRIC = "roc_auc"
MSS_COLUMNS = ("VehOdo", "WheelType", "Model")  # 20.10/4
# The search and the forest inside it are built in fit, out of mpfi's reach.
MODEL_PARAMS = ("n_iter",)
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))

PRICE = "MMRAcquisitionAuctionAveragePrice"
BY = ("Make", "Model", "Trim", "SubModel", "Color", "Transmission")
PARAM_GRID = {
    "randomforestclassifier__n_estimators": [int(x) for x in np.linspace(start=100, stop=1000, num=50)],
    "randomforestclassifier__max_features": ["sqrt", "sqrt"],  # "auto" (removed, 20.10/7) = "sqrt"
    "randomforestclassifier__max_depth": [2, 4, 6, 8],
}


class OwnGroupMeans(BaseEstimator, TransformerMixin):
    """Cells 10–11: the mean price by six columns, over the rows being transformed."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "OwnGroupMeans":
        return self

    def __sklearn_is_fitted__(self) -> bool:
        return True

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        for column in BY:
            X[f"mean_{PRICE}_{column}"] = X.groupby([column])[PRICE].transform("mean")
        return X.drop(columns=["RefId"])


class AuthorSearch(ClassifierMixin, BaseEstimator):
    """Cells 16, 21–28: the column lists from the dtypes, the pipeline and its random search."""

    def __init__(self, n_iter: int = 5, random_state: int = 0) -> None:
        self.n_iter = n_iter
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y: Any) -> "AuthorSearch":
        numerical = [c for c, dtype in zip(X.columns, X.dtypes)
                     if dtype.kind in ['i', 'f'] and c != 'PassengerId']
        categorical = [c for c, dtype in zip(X.columns, X.dtypes) if dtype.kind not in ['i', 'f']]
        preprocessor = make_column_transformer(
            (make_pipeline(KNNImputer(n_neighbors=2, weights="uniform"), MinMaxScaler()), numerical),
            (make_pipeline(SimpleImputer(strategy='constant', fill_value='missing'),
                           OneHotEncoder(categories='auto', handle_unknown='ignore')), categorical),
        )
        preprocessor_best = make_pipeline(preprocessor, VarianceThreshold(), SelectKBest(f_classif, k=50))
        model = make_pipeline(preprocessor_best,
                              RandomForestClassifier(n_estimators=100, random_state=self.random_state))
        self.search_ = RandomizedSearchCV(estimator=model, param_distributions=PARAM_GRID, cv=3, verbose=1,
                                          n_jobs=N_JOBS, n_iter=self.n_iter, scoring='f1',
                                          random_state=self.random_state)
        self.search_.fit(X, y)
        self.classes_ = self.search_.classes_
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return self.search_.predict_proba(X)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.search_.predict(X)


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    return Pipeline([("means", OwnGroupMeans()), ("model", AuthorSearch())])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    train, held = frame.loc[~test], frame.loc[test]
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    prepare, model = pipeline[:-1], pipeline.steps[-1][1]
    X = prepare.fit_transform(train.drop(columns=[TARGET]))
    X_train, _, y_train, _ = train_test_split(X, train[TARGET], test_size=0.3, random_state=0)
    model.fit(X_train, y_train)
    probabilities = model.predict_proba(prepare.transform(held.drop(columns=[TARGET])))[:, 1]
    metric = roc_auc_score(held[TARGET], probabilities)
    labels = kaggle.labels_at_share(probabilities, float(train[TARGET].mean()))
    return RunResult(float(metric), held.index.to_numpy(), labels)
