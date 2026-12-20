"""CES adapter: Kaggle kernel mohammadnaserian/don-t-get-kicked-pipeline (E70, 01.11.2026).

DontGetKicked: whether a car bought at auction is a bad buy. The notebook fits five
models one after another; the only submission (cells 50–51) predicts with `pipe`, which
the elastic-net logistic regression of cell 36 assigned last (cell 39 fits `pipeline`,
not `pipe`; cell 35 keeps its search in `best_model`), so that model is carried over
(21.10/1). It is re-expressed as an imblearn Pipeline; the notebook is not executed.
Cell numbers are those of don-t-get-kicked-pipeline.ipynb.

  split      — RefId as index (cell 3); train_test_split(test_size 0.30, random_state 42)
               of the training part (cell 5): the model learns on the 70 %, the 30 % only
               feed the author's printed reports and are not used here.
  prepare    — the author's functions, kept as written. On the training rows (fit): the
               screening of cells 6–7 (CV of the continuous columns under 0.1, mode share
               over 99 %, distinct share over 90 % of the rest, computed on these rows), out-of-range values to gaps
               (cells 9–10), `initial_preproc` (cell 11–12: eight columns dropped, Color
               "NOT AVAIL" a gap, Transmission/Nationality merged, Color and Make classes
               under 1 % of the rows to OTHER, PRIMEUNIT/AUCGUART gaps "unknown"),
               Isolation Forest outliers (contamination 0.01) on z-scored, label-coded
               complete rows replaced by the column medians (cells 14–15), columns over
               50 % gaps dropped (cells 21–22), median / mode imputation (cells 24–25) and
               Box-Cox of VehBCost and WarrantyCost added as new columns (cells 27–28).
               On the rows predicted (transform), the author's test order of cells 41–49:
               `initial_preproc` first, with the 1 % thresholds of the test rows
               themselves, then the screened columns dropped; cell 44 passes the
               training rows to `range_consistency` and keeps the test as it was, so no
               range check (kept); outliers by an Isolation Forest fitted on the test
               rows with their own medians; the imputers refitted on the imputed training
               rows (cell 48); Box-Cox fitted on the test rows. Each table is prepared on
               its own, as the author prepares it.
  oversample — RandomOverSampler(random_state 8) on the prepared training rows (cell 36).
  preprocess — ColumnTransformer of cell 36: StandardScaler then
               LinearDiscriminantAnalysis on the ten MMR prices, VehicleAge, VehOdo and the
               two Box-Cox columns; OneHotEncoder(drop first, unknown ignored) then
               StandardScaler on the eleven categorical columns; the rest dropped.
  model      — LogisticRegression(C 0.1, elastic net, l1_ratio 0.25, saga, random_state 8,
               default max_iter 100) (cell 36).

Seeds: the author fixes every random step (split 42, Isolation Forest 42, oversampler and
regression 8). The run's model seed s moves the random steps of the pipeline together,
Isolation Forest 42 + s, oversampler and regression 8 + s, so seed 0 is the author's; the
split of cell 5 is the author's protocol and stays at 42, as in chromerai/submission01.

Not carried over: the 30 % evaluation and printed reports (cells 5, 10, 25, 28 for
X_test; 33–36 prints), cell 31 (encoders and an XGBoost import no submission uses), the
LightGBM pipelines with RFECV and the grid search (cells 32–35) and the Keras network
(cells 37–39), whose models no submission uses; the submission file (cell 51). Cell 19
drops training rows with more than 35 gaps and cell 46 test rows with more than 12: the
table has 32 feature columns and at most 10 gaps in a row (11 after Color "NOT AVAIL"),
so neither drops a row; both are left out, which keeps every holdout row predicted.

Behaviour on today's libraries (20.10/7), the same as the E71 check gives the original:
strings are object columns, as the author's pandas read them; `fillna(inplace=True)` on a
column is an assignment (pandas 3 copy-on-write would leave the gaps); a column takes float
before its outliers get the median (pandas 3 refuses a fractional value in int64, the author's
pandas upcast it).

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
ROC AUC on the regression's probability, predictions are labels at the training part's
class share (20.10/5).
"""

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from imblearn.over_sampling import RandomOverSampler
from imblearn.pipeline import Pipeline
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline as SkPipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, PowerTransformer, StandardScaler

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "mohammadnaserian/don-t-get-kicked-pipeline"
COMPETITION = "DontGetKicked"
TASK = "binary"
TARGET = "IsBadBuy"
METRIC = "roc_auc"
MSS_COLUMNS = ("VehOdo", "WheelType", "Model")  # 20.10/4
SPLIT_SEED = kaggle.SPLIT_SEED
KEY = "RefId"
AUTHOR_SPLIT_SEED = 42
ISOLATION_SEED = 42
MODEL_SEED = 8

CONTINUOUS = [
    'VehYear', 'VehicleAge', 'VehOdo',
    'MMRAcquisitionAuctionAveragePrice', 'MMRAcquisitionAuctionCleanPrice',
    'MMRAcquisitionRetailAveragePrice', 'MMRAcquisitonRetailCleanPrice',
    'MMRCurrentAuctionAveragePrice', 'MMRCurrentAuctionCleanPrice',
    'MMRCurrentRetailAveragePrice', 'MMRCurrentRetailCleanPrice',
    'VehBCost', 'WarrantyCost',
]
RANGES = {
    'VehicleAge': (0, 30), 'VehOdo': (0, 120000),
    'MMRAcquisitionAuctionAveragePrice': (800, 46000), 'MMRAcquisitionAuctionCleanPrice': (1000, 46000),
    'MMRAcquisitionRetailAveragePrice': (1000, 46000), 'MMRAcquisitonRetailCleanPrice': (1000, 46000),
    'MMRCurrentAuctionAveragePrice': (300, 46000), 'MMRCurrentAuctionCleanPrice': (400, 46000),
    'MMRCurrentRetailAveragePrice': (800, 46000), 'MMRCurrentRetailCleanPrice': (1000, 46000),
    'VehBCost': (1000, 46000), 'WarrantyCost': (400, 8000),
}
OUTLIER_CONTINUOUS = [
    'VehicleAge', 'VehOdo', 'MMRAcquisitionAuctionAveragePrice',
    'MMRAcquisitionAuctionCleanPrice', 'MMRAcquisitionRetailAveragePrice',
    'MMRAcquisitonRetailCleanPrice', 'MMRCurrentAuctionAveragePrice',
    'MMRCurrentAuctionCleanPrice', 'MMRCurrentRetailAveragePrice',
    'MMRCurrentRetailCleanPrice', 'VehBCost', 'WarrantyCost',
]
CATEGORICAL = [
    'Auction', 'Color', 'Transmission', 'WheelType',
    'Nationality', 'Size', 'TopThreeAmericanName',
    'PRIMEUNIT', 'AUCGUART', 'IsOnlineSale', 'Make',
]
CONTINUOUS_TRANS = [
    'VehicleAge', 'VehOdo', 'MMRAcquisitionAuctionAveragePrice',
    'MMRAcquisitionAuctionCleanPrice', 'MMRAcquisitionRetailAveragePrice',
    'MMRAcquisitonRetailCleanPrice', 'MMRCurrentAuctionAveragePrice',
    'MMRCurrentAuctionCleanPrice', 'MMRCurrentRetailAveragePrice',
    'MMRCurrentRetailCleanPrice', 'VehBCost_transformed', 'WarrantyCost_transformed',
]


def _screened(data: pd.DataFrame, min_cv: float = 0.1, mode_threshold: float = 99,
              distinct_threshold: float = 90) -> list[str]:
    categorical = [j for j in data.columns if j not in CONTINUOUS]
    cv_values = data[CONTINUOUS].std() / data[CONTINUOUS].mean()
    screen_cv = cv_values[cv_values < min_cv].index.tolist()
    mode_category = data[categorical].apply(lambda x: x.value_counts().max() / len(x)) * 100
    screen_mode = mode_category[mode_category > mode_threshold].index.tolist()
    distinct_percentage = data[categorical].apply(lambda x: x.dropna().nunique() / x.count()) * 100
    screen_distinct = distinct_percentage[distinct_percentage > distinct_threshold].index.tolist()
    return list(set(screen_cv + screen_mode + screen_distinct))


def _range_consistency(data: pd.DataFrame) -> pd.DataFrame:
    data = data.copy()
    for column, (min_val, max_val) in RANGES.items():
        data[column] = data[column].apply(lambda x: x if min_val <= x <= max_val else None)
    return data


def _initial_preproc(data: pd.DataFrame) -> pd.DataFrame:
    processed = data.drop(columns=['PurchDate', 'Model', 'Trim', 'SubModel', 'BYRNO', 'VNZIP1', 'VNST',
                                   'WheelTypeID'])
    processed['Color'] = processed['Color'].replace('NOT AVAIL', np.nan)
    processed['Transmission'] = processed['Transmission'].replace(['Manual'], 'MANUAL')
    processed['Nationality'] = processed['Nationality'].replace(['OTHER', 'TOP LINE ASIAN'], 'OTHERS')
    threshold = 0.01 * len(processed)
    color_freq = processed['Color'].value_counts()
    processed['Color'] = processed['Color'].replace(color_freq[color_freq < threshold].index, 'OTHER')
    make_freq = processed['Make'].value_counts()
    processed['Make'] = processed['Make'].replace(make_freq[make_freq < threshold].index, 'OTHER')
    processed['PRIMEUNIT'] = processed['PRIMEUNIT'].fillna('unknown')
    processed['AUCGUART'] = processed['AUCGUART'].fillna('unknown')
    return processed


def _outliers_to_median(data: pd.DataFrame, seed: int, contamination: float = 0.01) -> pd.DataFrame:
    data = data.copy()
    inputs_iso = data.dropna()
    inputs_iso[OUTLIER_CONTINUOUS] = StandardScaler().fit_transform(inputs_iso[OUTLIER_CONTINUOUS])
    inputs_iso[CATEGORICAL] = inputs_iso[CATEGORICAL].apply(LabelEncoder().fit_transform)
    clf = IsolationForest(contamination=contamination, random_state=seed)
    clf.fit(inputs_iso)
    outlier_index = inputs_iso[clf.predict(inputs_iso) == -1].index
    for col in OUTLIER_CONTINUOUS:
        # pandas 3 refuses a fractional median in an int64 column; the author's pandas upcast it.
        data[col] = data[col].astype(float)
        data.loc[outlier_index, col] = data[col].median()
    return data


def _imputers(train: pd.DataFrame) -> tuple[list[str], list[str], SimpleImputer, SimpleImputer]:
    continuous = train.select_dtypes(exclude=['object', 'category']).columns.tolist()
    categorical = train.select_dtypes(include=['object', 'category']).columns.tolist()
    cont = SimpleImputer(strategy='median').fit(train[continuous])
    cat = SimpleImputer(strategy='most_frequent').fit(train[categorical])
    return continuous, categorical, cont, cat


def _impute(data: pd.DataFrame, fitted: tuple[list[str], list[str], SimpleImputer, SimpleImputer]) -> pd.DataFrame:
    continuous, categorical, cont, cat = fitted
    data = data.copy()
    data[continuous] = cont.transform(data[continuous])
    data[categorical] = cat.transform(data[categorical])
    return data


def _box_cox(data: pd.DataFrame) -> pd.DataFrame:
    out = data.copy()
    for feature in ["VehBCost", "WarrantyCost"]:
        method = 'yeo-johnson' if (data[feature] <= 0).any() else 'box-cox'
        out[f"{feature}_transformed"] = PowerTransformer(method=method, standardize=False).fit_transform(data[[feature]])
    return out


def _as_object(X: pd.DataFrame) -> pd.DataFrame:
    return X.astype({c: object for c in X.columns if pd.api.types.is_string_dtype(X[c])})


class AuthorPrepare(BaseEstimator, TransformerMixin):
    """Cells 6–28 on the training rows (fit), cells 41–49 on the rows predicted (transform)."""

    def __init__(self, random_state: int = 0) -> None:
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorPrepare":
        self.fit_transform(X, y)
        return self

    def fit_transform(self, X: pd.DataFrame, y: Any = None, **fit_params: Any) -> pd.DataFrame:
        seed = ISOLATION_SEED + self.random_state
        train = _as_object(X)
        self.drop_list_ = _screened(train)
        train = _range_consistency(train.drop(self.drop_list_, axis=1))
        train = _outliers_to_median(_initial_preproc(train), seed)
        missing = train.isnull().mean() * 100
        self.discard_missing_col_ = missing[missing > 50].index.tolist()
        train = train.drop(self.discard_missing_col_, axis=1)
        train = _impute(train, _imputers(train))
        self.imputed_train_ = train
        return _box_cox(train)

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        seed = ISOLATION_SEED + self.random_state
        test = _initial_preproc(_as_object(X)).drop(self.drop_list_, axis=1)
        test = _outliers_to_median(test, seed).drop(self.discard_missing_col_, axis=1)
        test = _impute(test, _imputers(self.imputed_train_))
        return _box_cox(test)


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    numerical = SkPipeline([('scaler', StandardScaler()), ('LDA', LinearDiscriminantAnalysis(n_components=None))])
    nominal = SkPipeline([('encoder', OneHotEncoder(drop='first', handle_unknown='ignore', sparse_output=False)),
                          ('scaler', StandardScaler())])
    preprocessor = ColumnTransformer([('num', numerical, CONTINUOUS_TRANS), ('nom', nominal, CATEGORICAL)],
                                     remainder='drop')
    model = LogisticRegression(C=0.1, l1_ratio=0.25, penalty='elasticnet', solver='saga', random_state=MODEL_SEED)
    return Pipeline([("prepare", AuthorPrepare()), ("oversample", RandomOverSampler(random_state=MODEL_SEED)),
                     ("preprocessor", preprocessor), ("model", model)])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    seeded = {k: MODEL_SEED + model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    if "prepare" in pipeline.named_steps:
        pipeline.set_params(prepare__random_state=model_seed)
    features = frame.drop(columns=[TARGET]).set_index(KEY)
    target = frame[TARGET].set_axis(features.index)
    X_train, _, y_train, _ = train_test_split(features.loc[~test], target.loc[~test], test_size=0.30,
                                              random_state=AUTHOR_SPLIT_SEED)
    pipeline.fit(X_train, y_train)
    probabilities = pipeline.predict_proba(features.loc[test])[:, 1]
    metric = roc_auc_score(frame.loc[test, TARGET], probabilities)
    labels = kaggle.labels_at_share(probabilities, float(frame.loc[~test, TARGET].mean()))
    return RunResult(float(metric), frame.index[test].to_numpy(), labels)
