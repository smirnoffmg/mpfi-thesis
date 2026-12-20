"""CES adapter: Kaggle kernel funxexcel/santander-xgb-pipeline-auc-0-80 (E70, 03.11.2026).

santander-customer-satisfaction: whether a customer is unsatisfied. The author already
writes a scikit-learn Pipeline and tunes it whole by random search; here it is rebuilt
as written, the notebook is not executed. Cell numbers are those of the .ipynb.

  rows     — ID and TARGET dropped (cell 6); every column is numeric, so the list of
             categorical features is empty (cell 9). The search sees 70 % of the
             training part, train_test_split(test_size 0.3, random_state 0) (cell 12);
             the other 30 % only feed the author's printed scores.
  prepare  — make_column_transformer: KNNImputer(n_neighbors 2, uniform) and
             MinMaxScaler over the numeric columns; the categorical branch
             (SimpleImputer 'missing' + OneHotEncoder) gets no columns (cell 14); then
             VarianceThreshold(), SelectKBest(f_classif, k 15), PCA(4) (cell 15). The
             competition's table has no gaps, so the imputer passes the values through.
  model    — XGBClassifier() with the library defaults behind them (cell 16), the whole
             make_pipeline tuned by RandomizedSearchCV over learning_rate, max_depth,
             min_child_weight, gamma and colsample_bytree (5 draws, 5-fold unshuffled
             CV, ROC AUC; cells 18–20) and refitted on the 70 %; its best pipeline
             scores the holdout (cell 27). The search is part of the model, as with
             the searched models of the E70 adapters: the submission takes whatever it
             chooses.

The author seeds neither the search nor XGBoost (the library default seed 0); the
run's model seed is given to both (decision 01.11 a); at seed 0 the xgboost seed is the
author's.

Not carried over: train.head and the feature lists printed (cells 4, 10, 11), the
best estimator shown (cell 21), the printed accuracy and AUC on the author's 70/30
split (cells 23–25), the submission file (cells 28–30).

Library drift (20.10/7): today's defaults of xgboost (hist trees) and scikit-learn
(PCA's automatic solver).

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
ROC AUC, predictions are labels at the training part's class share (20.10/5).

Data: the competition's training frame as check-data built it (E65), cached as
<data_dir>/frame.parquet on first load.
"""

import os
from pathlib import Path

import pandas as pd
from sklearn.compose import make_column_selector, make_column_transformer
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, VarianceThreshold, f_classif
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import RandomizedSearchCV, train_test_split
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder
from xgboost import XGBClassifier

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "funxexcel/santander-xgb-pipeline-auc-0-80"
COMPETITION = "santander-customer-satisfaction"
TASK = "binary"
TARGET = "TARGET"
METRIC = "roc_auc"
MSS_COLUMNS = ("var15", "saldo_medio_var5_hace2", "saldo_medio_var5_ult1")  # 20.10/4
SPLIT_SEED = kaggle.SPLIT_SEED
ID = "ID"
AUTHOR_SPLIT_SEED = 0

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))
PARAM_GRID = {
    "xgbclassifier__learning_rate": [0.05, 0.10, 0.15, 0.20, 0.25, 0.30],
    "xgbclassifier__max_depth": [3, 4, 5, 6, 8, 10, 12, 15],
    "xgbclassifier__min_child_weight": [1, 3, 5, 7],
    "xgbclassifier__gamma": [0.0, 0.1, 0.2, 0.3, 0.4],
    "xgbclassifier__colsample_bytree": [0.3, 0.4, 0.5, 0.7],
}


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def _author_pipeline() -> Pipeline:
    # Cell 9 sorts the columns by dtype kind of the training table; the selectors do the same at fit.
    numerical = make_column_selector(dtype_include=["integer", "floating"])
    categorical = make_column_selector(dtype_exclude=["integer", "floating"])
    preprocessor = make_column_transformer(
        (make_pipeline(KNNImputer(n_neighbors=2, weights="uniform"), MinMaxScaler()), numerical),
        (make_pipeline(SimpleImputer(strategy="constant", fill_value="missing"),
                       OneHotEncoder(categories="auto", handle_unknown="ignore")), categorical),
    )
    preprocessor_best = make_pipeline(preprocessor, VarianceThreshold(), SelectKBest(f_classif, k=15),
                                      PCA(n_components=4))
    return make_pipeline(preprocessor_best, XGBClassifier(random_state=0, n_jobs=N_JOBS))


def build_pipeline() -> Pipeline:
    search = RandomizedSearchCV(estimator=_author_pipeline(), param_distributions=PARAM_GRID, cv=5,
                                n_jobs=N_JOBS, scoring="roc_auc", n_iter=5, random_state=0)
    return Pipeline([("model", search)])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    features = frame.drop(columns=[ID, TARGET])
    x_train, _, y_train, _ = train_test_split(features.loc[~test], frame.loc[~test, TARGET], test_size=0.3,
                                              random_state=AUTHOR_SPLIT_SEED)
    pipeline.fit(x_train, y_train)
    probabilities = pipeline.predict_proba(features.loc[test])[:, 1]
    metric = roc_auc_score(frame.loc[test, TARGET], probabilities)
    labels = kaggle.labels_at_share(probabilities, float(frame.loc[~test, TARGET].mean()))
    return RunResult(float(metric), frame.index[test].to_numpy(), labels)
