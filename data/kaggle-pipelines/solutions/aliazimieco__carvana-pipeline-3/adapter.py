"""CES adapter: Kaggle kernel aliazimieco/carvana-pipeline-3 (E70, 03.11.2026).

DontGetKicked: whether a car bought at auction is a bad buy. The notebook fits its
pipelines twice: on 80 % of the training table (cells 4–43, with a first submission in
cells 47–59), then, in cells 60–70, the same preparation and `pipeline_2` again on the
whole training table, and writes the final submission from that refit (cell 70). That
last submission is carried over (21.10/1), re-expressed as an imblearn Pipeline; the
notebook is not executed. Cell numbers are those of carvana-pipeline-3.ipynb.

  clean       — `drop_columns` (cell 3: PurchDate, VehYear, Model, Trim, SubModel,
                WheelTypeID, BYRNO, VNZIP1, VNST) and `initial_preproc` (cell 6: values
                outside the author's ranges of twelve numeric columns become gaps,
                Transmission "Manual" → "MANUAL", Color "NOT AVAIL" a gap, Color and Make
                classes under 1 % to OTHER), applied to each table on its own (cells
                62–63): the 1 % shares of the rows predicted are those rows' own, as the
                author computes them on the test table.
  screen      — `feature_screening` on the training rows (cells 8, 64: CV of the numeric
                columns under 0.1, mode share over 99 %, distinct share over 90 %), the
                columns found dropped from both tables, then PRIMEUNIT and AUCGUART
                (cell 65).
  outliers    — training rows that IsolationForest(contamination 0.01, random_state 42)
                marks as outliers on z-scored, one-hot coded (drop first) rows with gaps
                filled by mean / mode are dropped (cells 11, 66); the rows predicted are
                kept whole.
  prices      — training rows with four or more of the eight MMR prices missing are
                dropped (cells 13, 67).
  impute      — median for numeric, most frequent for object columns, fitted on the
                remaining training rows, applied to both tables (cells 15, 68).
  preprocessor— ColumnTransformer of cell 43 (`pipeline_2`): MinMaxScaler then
                LinearDiscriminantAnalysis(n_components 1) on the numeric columns;
                OneHotEncoder(drop first, unknown ignored) then MinMaxScaler on the object
                columns; nothing is left for the passthrough. The author's column lists
                come from cell 23 (dtypes of the 80 % training rows); here they are the
                same dtype selection on the training rows the step is fitted on — on the
                shared training part both give the same columns.
  wrapper     — RFECV(LinearRegression, step 1, min_features_to_select 32, cv 5)
                (cell 33).
  model       — LogisticRegression(no penalty, C 1, class_weight balanced) (cell 43).

Seeds: the only random step is the Isolation Forest, seeded 42 by the author; the run's
model seed s gives it 42 + s, so seed 0 is the author's. RFECV's folds are unshuffled
KFold (the wrapper's estimator is a regressor), LDA and lbfgs are deterministic.

Not carried over: cells 0–1 (listing inputs, pip), the 80 % split and everything fitted
only on it — the power transform of VehBCost and WarrantyCost (cells 20–22, used only by
the 80 % pipelines), `pipeline_1` (cell 42), the 80 % fit of `pipeline_2` and its printed
accuracy (cell 43), the first submission (cells 47–59, which predicts the untransformed
test with the model fitted on transformed columns); the CSV dumps of cell 19; the
commented-out pipelines (cells 25–41, 44–46: ChiMerge, PCA, SVC, XGBoost, Keras); the
submission file (cell 70).

Behaviour on today's libraries (20.10/7), the same as the E71 check gives the original:
strings are object columns, as the author's pandas read them (`select_dtypes` sorts the
columns by that). scikit-learn 1.9 warns that `penalty` is deprecated; None still means no
penalty.

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
ROC AUC on the regression's probability, predictions are labels at the training part's
class share (20.10/5).
"""

import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from imblearn.pipeline import Pipeline
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import IsolationForest
from sklearn.feature_selection import RFECV
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline as SkPipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, StandardScaler

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "aliazimieco/carvana-pipeline-3"
COMPETITION = "DontGetKicked"
TASK = "binary"
TARGET = "IsBadBuy"
METRIC = "roc_auc"
MSS_COLUMNS = ("VehOdo", "WheelType", "Model")  # 20.10/4
SPLIT_SEED = kaggle.SPLIT_SEED
KEY = "RefId"
ISOLATION_SEED = 42

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))

COLUMNS_TO_DROP = ['PurchDate', 'VehYear', 'Model', 'Trim', 'SubModel', 'WheelTypeID', 'BYRNO', 'VNZIP1', 'VNST']
DROP_LIST_3 = ['PRIMEUNIT', 'AUCGUART']
COLUMN_RANGES = {
    'VehicleAge': (0, 30),
    'VehOdo': (0, 120000),
    'MMRAcquisitionAuctionAveragePrice': (800, 46000),
    'MMRAcquisitionAuctionCleanPrice': (1000, 46000),
    'MMRAcquisitionRetailAveragePrice': (1000, 46000),
    'MMRAcquisitonRetailCleanPrice': (1000, 46000),
    'MMRCurrentAuctionAveragePrice': (300, 46000),
    'MMRCurrentAuctionCleanPrice': (400, 46000),
    'MMRCurrentRetailAveragePrice': (800, 46000),
    'MMRCurrentRetailCleanPrice': (1000, 46000),
    'VehBCost': (1000, 46000),
    'WarrantyCost': (400, 8000),
}
PRICE_COLUMNS = [
    'MMRAcquisitionAuctionAveragePrice', 'MMRAcquisitionAuctionCleanPrice',
    'MMRAcquisitionRetailAveragePrice', 'MMRAcquisitonRetailCleanPrice',
    'MMRCurrentAuctionAveragePrice', 'MMRCurrentAuctionCleanPrice',
    'MMRCurrentRetailAveragePrice', 'MMRCurrentRetailCleanPrice',
]


def _as_object(X: pd.DataFrame) -> pd.DataFrame:
    return X.astype({c: object for c in X.columns if pd.api.types.is_string_dtype(X[c])})


def _drop_columns(df: pd.DataFrame) -> pd.DataFrame:
    existing_columns = [col for col in COLUMNS_TO_DROP if col in df.columns]
    if not existing_columns:
        return df
    return df.drop(columns=existing_columns, inplace=False)


def _initial_preproc(data: pd.DataFrame) -> pd.DataFrame:
    processed_data = data.copy()
    for column, (min_val, max_val) in COLUMN_RANGES.items():
        processed_data[column] = processed_data[column].apply(lambda x: x if min_val <= x <= max_val else None)
    processed_data['Transmission'] = processed_data['Transmission'].replace('Manual', 'MANUAL')
    processed_data['Color'] = processed_data['Color'].replace('NOT AVAIL', np.nan)
    threshold = 0.01
    for column in ['Color', 'Make']:
        freq = processed_data[column].value_counts(normalize=True)
        rare_classes = freq[freq < threshold].index
        processed_data[column] = processed_data[column].apply(lambda x: 'OTHER' if x in rare_classes else x)
    return processed_data


def _feature_screening(data: pd.DataFrame, min_cv: float = 0.1, mode_threshold: float = 99,
                       distinct_threshold: float = 90) -> list[str]:
    categorical_fields = data.select_dtypes(include=['object', 'category']).columns.tolist()
    continuous_fields = data.select_dtypes(exclude=['object', 'category']).columns.tolist()
    cv_values = data[continuous_fields].std() / data[continuous_fields].mean()
    screen_cv = cv_values[cv_values < 0.1].index.tolist()
    mode_category = (data[categorical_fields].apply(lambda x: x.value_counts().max() / len(x)) * 100)
    screen_mode = mode_category[mode_category > mode_threshold].index.tolist()
    distinct_percentage = (data[categorical_fields].apply(lambda x: x.dropna().nunique() / x.count()) * 100)
    screen_distinct = distinct_percentage[distinct_percentage > distinct_threshold].index.tolist()
    return list(set(screen_cv + screen_mode + screen_distinct))


def _outlier_index(data: pd.DataFrame, seed: int) -> pd.Index:
    inputs_iso = data.copy()
    continuous_fields = inputs_iso.select_dtypes(include=['int64', 'float64']).columns
    categorical_fields = inputs_iso.select_dtypes(include=['object']).columns
    for col in inputs_iso.columns:
        if col in continuous_fields:
            inputs_iso[col] = inputs_iso[col].fillna(inputs_iso[col].mean())
        elif col in categorical_fields:
            inputs_iso[col] = inputs_iso[col].fillna(inputs_iso[col].mode().iloc[0])
    encoder = OneHotEncoder(drop='first', handle_unknown='ignore', sparse_output=False)
    encoded = pd.DataFrame(encoder.fit_transform(inputs_iso[categorical_fields]),
                           columns=encoder.get_feature_names_out())
    encoded = pd.concat([encoded, inputs_iso[continuous_fields].reset_index(drop=True)], axis=1)
    scaled = StandardScaler().fit_transform(encoded)
    clf = IsolationForest(contamination=0.01, random_state=seed)
    clf.fit(scaled)
    inputs_iso['outlier'] = clf.predict(scaled)
    return inputs_iso[inputs_iso['outlier'] == -1].index


class AuthorClean(BaseEstimator, TransformerMixin):
    """Cells 3, 6, 62–63: each table cleaned on its own, rare classes by its own shares."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorClean":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return _initial_preproc(_drop_columns(_as_object(X)))


class Screen(BaseEstimator, TransformerMixin):
    """Cells 8, 64–65: columns screened on the training rows, then PRIMEUNIT and AUCGUART."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "Screen":
        self.drop_list_ = _feature_screening(X, min_cv=0.1, mode_threshold=99, distinct_threshold=90)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return X.drop(self.drop_list_, axis=1).drop(DROP_LIST_3, axis=1)


class OutlierRows(BaseEstimator):
    """Cells 11, 66: Isolation Forest outliers among the training rows are dropped."""

    def __init__(self, random_state: int = ISOLATION_SEED) -> None:
        self.random_state = random_state

    def fit_resample(self, X: pd.DataFrame, y: pd.Series) -> tuple[pd.DataFrame, pd.Series]:
        outlier_index = _outlier_index(X, self.random_state)
        return X.drop(outlier_index.tolist()), y.drop(outlier_index.tolist())


class PriceRows(BaseEstimator):
    """Cells 13, 67: training rows with four or more MMR prices missing are dropped."""

    def __init__(self, max_missing_values_threshold: int = 4) -> None:
        self.max_missing_values_threshold = max_missing_values_threshold

    def fit_resample(self, X: pd.DataFrame, y: pd.Series) -> tuple[pd.DataFrame, pd.Series]:
        kept = X[X[PRICE_COLUMNS].isnull().sum(axis=1) < self.max_missing_values_threshold]
        return kept, y.loc[kept.index]


class AuthorImpute(BaseEstimator, TransformerMixin):
    """Cells 15, 68: median and most-frequent imputers fitted on the training rows."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorImpute":
        self.numeric_columns_ = X.select_dtypes(include=['float64', 'int64']).columns
        self.categorical_columns_ = X.select_dtypes(include=['object']).columns
        self.numeric_imputer_ = SimpleImputer(strategy='median').fit(X[self.numeric_columns_])
        self.categorical_imputer_ = SimpleImputer(strategy='most_frequent').fit(X[self.categorical_columns_])
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        X[self.numeric_columns_] = self.numeric_imputer_.transform(X[self.numeric_columns_])
        X[self.categorical_columns_] = self.categorical_imputer_.transform(X[self.categorical_columns_])
        return X


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    numerical = SkPipeline([('scaler', MinMaxScaler()), ('lda', LinearDiscriminantAnalysis(n_components=1))])
    categorical = SkPipeline([
        ('encoder', OneHotEncoder(drop='first', handle_unknown='ignore', sparse_output=False)),
        ('scaler', MinMaxScaler()),
    ])
    preprocessor = ColumnTransformer(transformers=[
        ('num', numerical, make_column_selector(dtype_exclude=['object', 'category'])),
        ('cat', categorical, make_column_selector(dtype_include=['object', 'category'])),
    ], remainder='passthrough')
    wrapper = RFECV(estimator=LinearRegression(), step=1, min_features_to_select=32, cv=5, n_jobs=N_JOBS)
    model = LogisticRegression(penalty=None, C=1.0, fit_intercept=True, class_weight='balanced', l1_ratio=None)
    return Pipeline([
        ("clean", AuthorClean()),
        ("screen", Screen()),
        ("outliers", OutlierRows()),
        ("prices", PriceRows()),
        ("impute", AuthorImpute()),
        ("preprocessor", preprocessor),
        ("wrapper", wrapper),
        ("model", model),
    ])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    seeded = {k: ISOLATION_SEED + model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    features = frame.drop(columns=[TARGET]).set_index(KEY)
    target = frame[TARGET].set_axis(features.index)
    pipeline.fit(features.loc[~test], target.loc[~test])
    probabilities = pipeline.predict_proba(features.loc[test])[:, 1]
    metric = roc_auc_score(frame.loc[test, TARGET], probabilities)
    labels = kaggle.labels_at_share(probabilities, float(frame.loc[~test, TARGET].mean()))
    return RunResult(float(metric), frame.index[test].to_numpy(), labels)
