"""CES adapter: Kaggle kernel balajinagappan/don-t-get-kicked-sklearn-from-scratch (E70, 01.11.2026).

DontGetKicked: whether a car bought at auction is a bad buy. The notebook's final model
re-expressed as a scikit-learn Pipeline; the notebook is not executed. Cell numbers are
those of don-t-get-kicked-sklearn-from-scratch.ipynb.

  clean    — RefId, BYRNO, VNZIP1, PurchDate dropped (cell 21); Model, Trim, SubModel,
             VehYear, WheelTypeID, VNST dropped (cell 34). On the training rows
             Transmission "Manual" becomes "MANUAL" (cell 26) and gaps of eight text
             columns take the author's training labels; on the rows predicted, the
             author's test labels, kept as written (cell 41): TopThreeAmericanName,
             Size, WheelType, Nationality and Transmission gaps of the test all become
             "Trans_unk", which the encoder never saw on training rows except in Size and
             Transmission, so elsewhere they code as all zeros. The training variant runs
             in fit_transform, the test variant in transform.
  prepare  — numeric columns (non-object, cell 38): gaps take the mean of the training
             rows (SimpleImputer, cell 39), then MinMaxScaler fitted on the training rows
             (cell 43); text columns (object, cell 38): OneHotEncoder fitted on the
             training rows, unseen values ignored (cell 42). Numeric columns first,
             one-hot columns after (cell 44). All of it is fitted on every training row,
             before the split below, as in the notebook.
  model    — RandomForestClassifier(100 trees, max_depth 16, random_state 42 at the
             author's seed; cell 59), fitted on 75 % of the training rows,
             train_test_split(test_size 0.25, random_state 42) (cell 45); its
             probabilities are the submission (cell 62).

Not carried over: EDA and plots (cells 6–16), the data dictionary print (cell 19),
missing-value and value-count prints (cells 22–25, 27–28, 30–32, 35, 40), the constant
baseline (cell 47), the decision trees and their depth sweep (cells 49–52; cell 52's
submission is overwritten by cell 62), the forests tried before the final one and the
depth sweep (cells 55–58), feature importance (cells 60–61), the submission file.
Strings are read as object columns, as pandas did when the notebook was written (20.10/7),
so the author's dtype selection sees them as text.

Randomness: the forest's random_state takes the model seed; the author's split keeps its
random_state 42, which is not a model seed. The forest runs on CES_N_JOBS threads (the
author's n_jobs=-1 does not change the trees).

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
ROC AUC on the forest's probability, predictions are labels at the training part's class
share (20.10/5).

Data: the competition's training frame as check-data built it (E65), cached as
<data_dir>/frame.parquet on first load.
"""

import os
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "balajinagappan/don-t-get-kicked-sklearn-from-scratch"
COMPETITION = "DontGetKicked"
TASK = "binary"
TARGET = "IsBadBuy"
METRIC = "roc_auc"
MSS_COLUMNS = ("VehOdo", "WheelType", "Model")  # 20.10/4
SPLIT_SEED = kaggle.SPLIT_SEED
AUTHOR_SEED = 42

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))

COLUMNS_TO_DROP = (
    ['RefId', 'BYRNO', 'VNZIP1', 'PurchDate']
    + ['Model', 'Trim', 'SubModel', 'VehYear', 'WheelTypeID', 'VNST']
)
TRAIN_LABELS = {'Transmission': 'Trans_unk', 'WheelType': 'WheelType_unk', 'Nationality': 'Nationality_unk',
                'Size': 'Trans_unk', 'TopThreeAmericanName': 'TopThreeAmericanName_unk',
                'PRIMEUNIT': 'PRIMEUNIT_unk', 'AUCGUART': 'AUCGUART_unk', 'Color': 'Color_unk'}
TEST_LABELS = {'TopThreeAmericanName': 'Trans_unk', 'Size': 'Trans_unk', 'WheelType': 'Trans_unk',
               'Nationality': 'Trans_unk', 'Transmission': 'Trans_unk', 'PRIMEUNIT': 'PRIMEUNIT_unk',
               'AUCGUART': 'AUCGUART_unk', 'Color': 'Color_unk'}


class AuthorClean(BaseEstimator, TransformerMixin):
    """Cells 21, 26, 34, 41: the training rows and the predicted rows are cleaned differently."""

    def __init__(self, columns: tuple[str, ...] = tuple(COLUMNS_TO_DROP)) -> None:
        self.columns = columns

    def _common(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.drop(columns=list(self.columns), errors="ignore")
        return X.astype({c: object for c in X.columns if pd.api.types.is_string_dtype(X[c])})

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorClean":
        return self

    def fit_transform(self, X: pd.DataFrame, y: Any = None, **fit_params: Any) -> pd.DataFrame:
        X = self._common(X)
        if 'Transmission' in X.columns:
            X['Transmission'] = X['Transmission'].replace("Manual", "MANUAL")
        return X.fillna({c: v for c, v in TRAIN_LABELS.items() if c in X.columns})

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = self._common(X)
        return X.fillna({c: v for c, v in TEST_LABELS.items() if c in X.columns})


def build_pipeline() -> Pipeline:
    numeric = Pipeline([("impute", SimpleImputer(strategy="mean")), ("scale", MinMaxScaler())])
    prepare = ColumnTransformer([
        ("numeric", numeric, make_column_selector(dtype_exclude=object)),
        ("text", OneHotEncoder(sparse_output=False, handle_unknown="ignore"),
         make_column_selector(dtype_include=object)),
    ])
    return Pipeline([
        ("clean", AuthorClean()),
        ("prepare", prepare),
        ("model", RandomForestClassifier(n_estimators=100, max_depth=16, random_state=AUTHOR_SEED,
                                         n_jobs=N_JOBS)),
    ])


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    features = frame.drop(columns=[TARGET])
    prepare, model = pipeline[:-1], pipeline.steps[-1][1]
    X = prepare.fit_transform(features.loc[~test], frame.loc[~test, TARGET])
    X_fit, _, y_fit, _ = train_test_split(X, frame.loc[~test, TARGET], test_size=0.25,
                                          random_state=AUTHOR_SEED)
    model.fit(X_fit, y_fit)
    probabilities = model.predict_proba(prepare.transform(features.loc[test]))[:, 1]
    metric = roc_auc_score(frame.loc[test, TARGET], probabilities)
    labels = kaggle.labels_at_share(probabilities, float(frame.loc[~test, TARGET].mean()))
    return RunResult(float(metric), frame.index[test].to_numpy(), labels)
