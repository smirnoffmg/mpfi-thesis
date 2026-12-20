"""CES adapter: Kaggle kernel shmousavi02/dm-excercise-dontgetkicked-pipeline (E70, 03.11.2026).

DontGetKicked: whether a car bought at auction is a bad buy. A course exercise: the
notebook prepares three feature sets (original, ChiMerge-discretized, power-transformed)
and fits four pipelines on each, scoring F1 on its own 30 % split; it writes no
submission. Its closing note names PipeLine 1 as the best (cell 48) without naming the
feature set; the last fit of PipeLine 1, the `pipe_1` the notebook keeps and shows (cell
38), is the one on the transformed set, and that is carried over (21.10/1 by analogy: the
named pipeline, its last fit). It is re-expressed as a scikit-learn Pipeline; the notebook
is not executed. Cell numbers are those of dm-excercise-dontgetkicked-pipeline.ipynb.

  split      — RefId as index (cell 1); train_test_split(test_size 0.30, random_state 717)
               of the training part (cell 5): the model learns on the 70 %, the 30 % only
               feed the author's printed F1 and are not used here.
  prepare    — the author's functions, kept as written. On the training rows (fit):
               `initial_preproc` (cell 2: ten columns dropped, AUCGUART gaps "unknown",
               Color "NOT AVAIL" a gap and five rare colours "OTHER Color", Transmission
               "Manual" → "MANUAL", IsOnlineSale an object column), `feature_screening`
               (cells 7–8: CV of the numeric columns under 0.1, mode share over 99 %,
               distinct share over 90 %), values outside the author's ranges of twelve
               numeric columns to gaps (cells 10–11), rows that IsolationForest
               (contamination auto, random_state 42) marks as outliers on mean / mode
               filled, one-hot (drop first), z-scored rows dropped (cells 13–14), rows with
               more than three of the eight MMR prices missing dropped (cells 17–18),
               columns over 20 % gaps dropped (cells 20–21), KNNImputer on the numeric and
               most-frequent SimpleImputer on the object columns (cells 22–23), and a
               PowerTransformer (Box-Cox, or Yeo-Johnson where a value is not positive;
               not standardized) per numeric column, added as `<column>_transformed`
               (cells 29–30). On the rows predicted (transform), the author's X_test path:
               the same `initial_preproc`, the screened and the sparse columns dropped,
               the range check, the imputers and the power transforms fitted on the
               training rows; no row is dropped.
  select     — the transformed set of cell 32: the object columns and the columns from
               position 34 on of the table the notebook has by then (22 prepared columns,
               then one ChiMerge column and one transformed column per numeric column).
  preprocess — ColumnTransformer of cell 37: StandardScaler on the transformed columns;
               OneHotEncoder(drop first, unknown ignored) then StandardScaler on the
               object columns; nothing is left for the passthrough.
  model      — DecisionTreeClassifier(entropy, max_depth 6, min_samples_split 5,
               min_samples_leaf 20, class_weight balanced, random_state 111) (cell 37),
               fitted on the target as int (cell 38).

Seeds: the author fixes every random step (split 717, Isolation Forest 42, tree 111). The
run's model seed s moves the random steps of the pipeline together, Isolation Forest 42 + s
and tree 111 + s, so seed 0 is the author's; the split of cell 5 is the author's protocol
and stays at 717, as in chromerai/submission01.

Not carried over: the missing-value reports (cells 16, 19); the ChiMerge discretization
(cells 25–27: `pip install scorecardbundle`, `discretizer`), whose columns the transformed
set does not use — only their places in the table are kept, since cell 32 picks the
transformed columns by position; the original and discretized feature sets and their fits
of PipeLine 1 (cell 38); PipeLines 2–4 (cells 35, 40–47: RFECV wrapper, PCA), whose models
the author did not choose; the printed F1 scores; the CSV dumps (cells 33, 49).

Behaviour on today's libraries (20.10/7), the same as the E71 check gives the original:
strings are object columns, as the author's pandas read them (`select_dtypes` sorts the
columns by that); `drop(columns=..., axis=1)` loses the redundant axis, which pandas 3 refuses.

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
ROC AUC on the tree's probability, predictions are labels at the training part's class
share (20.10/5).
"""

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.ensemble import IsolationForest
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, PowerTransformer, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "shmousavi02/dm-excercise-dontgetkicked-pipeline"
COMPETITION = "DontGetKicked"
TASK = "binary"
TARGET = "IsBadBuy"
METRIC = "roc_auc"
MSS_COLUMNS = ("VehOdo", "WheelType", "Model")  # 20.10/4
SPLIT_SEED = kaggle.SPLIT_SEED
ID = "RefId"
AUTHOR_SPLIT_SEED = 717
FOREST_SEED = 42
TREE_SEED = 111

PRICES = ['MMRAcquisitionAuctionAveragePrice', 'MMRAcquisitionAuctionCleanPrice',
          'MMRAcquisitionRetailAveragePrice', 'MMRAcquisitonRetailCleanPrice',
          'MMRCurrentAuctionAveragePrice', 'MMRCurrentAuctionCleanPrice',
          'MMRCurrentRetailAveragePrice', 'MMRCurrentRetailCleanPrice']
RANGES = {'VehicleAge': (0, 10), 'VehOdo': (4000, 116000),
          'MMRAcquisitionAuctionAveragePrice': (800, 36000),
          'MMRAcquisitionAuctionCleanPrice': (1000, 37000),
          'MMRAcquisitionRetailAveragePrice': (1400, 40000),
          'MMRAcquisitonRetailCleanPrice': (1600, 42000),
          'MMRCurrentAuctionAveragePrice': (400, 36000),
          'MMRCurrentAuctionCleanPrice': (600, 37000),
          'MMRCurrentRetailAveragePrice': (900, 40000),
          'MMRCurrentRetailCleanPrice': (1200, 42000),
          'VehBCost': (1400, 39000), 'WarrantyCost': (400, 7500)}


def initial_preproc(data: pd.DataFrame) -> pd.DataFrame:
    processed_data = data.copy()
    columns_list = ['PurchDate', 'VehYear', 'Model', 'Trim', 'SubModel', 'WheelTypeID', 'PRIMEUNIT', 'BYRNO',
                    'VNZIP1', 'VNST']
    processed_data = processed_data.drop(columns=columns_list)
    processed_data['AUCGUART'] = processed_data['AUCGUART'].fillna('unknown')
    processed_data['Color'] = processed_data['Color'].replace('NOT AVAIL', np.nan)
    processed_data['Transmission'] = processed_data['Transmission'].replace('Manual', 'MANUAL')
    processed_data['Color'] = processed_data['Color'].replace(['BROWN', 'OTHER', 'ORANGE', 'PURPLE', 'YELLOW'],
                                                              'OTHER Color')
    # The author also casts IsBadBuy here; the target is not among the features.
    processed_data[['IsOnlineSale']] = processed_data[['IsOnlineSale']].astype('object')
    return processed_data


def feature_screening(data: pd.DataFrame, min_cv: float = 0.1, mode_threshold: float = 99,
                      distinct_threshold: float = 90) -> list[str]:
    processed_data = data.copy()
    categorical = processed_data.select_dtypes(include=['object', 'category']).columns.tolist()
    continuous = processed_data.select_dtypes(exclude=['object', 'category']).columns.tolist()
    cv_values = processed_data[continuous].std() / processed_data[continuous].mean()
    screen_cv = cv_values[cv_values < min_cv].index.tolist()
    mode_category = (processed_data[categorical].apply(lambda x: x.value_counts().max() / len(x)) * 100)
    screen_mode = mode_category[mode_category > mode_threshold].index.tolist()
    distinct_percentage = (processed_data[categorical].apply(lambda x: x.dropna().nunique() / x.count()) * 100)
    screen_distinct = distinct_percentage[distinct_percentage > distinct_threshold].index.tolist()
    # A set, as the author's: only membership is used (drop).
    return list(set(screen_cv + screen_mode + screen_distinct))


def logical_range_handling(data: pd.DataFrame) -> pd.DataFrame:
    inputs_lr = data.copy()
    for column, (min_val, max_val) in RANGES.items():
        inputs_lr[column] = inputs_lr[column].apply(
            lambda x, lo=min_val, hi=max_val: x if lo <= x <= hi else None)
    return inputs_lr


def outlier_positions(data: pd.DataFrame, random_state: int, contamination: Any = 'auto') -> list[int]:
    inputs_iso = data.copy()
    categorical = inputs_iso.select_dtypes(include=['object', 'category']).columns.tolist()
    continuous = inputs_iso.select_dtypes(exclude=['object', 'category']).columns.tolist()
    for col in inputs_iso.columns:
        if col in continuous:
            inputs_iso[col] = inputs_iso[col].fillna(inputs_iso[col].mean())
        elif col in categorical:
            inputs_iso[col] = inputs_iso[col].fillna(inputs_iso[col].mode().iloc[0])
    one_hot_encoder = OneHotEncoder(drop='first', handle_unknown='ignore', sparse_output=False)
    one_hot_encoded = one_hot_encoder.fit_transform(inputs_iso[categorical])
    one_hot_encoded_df = pd.DataFrame(one_hot_encoded, columns=one_hot_encoder.get_feature_names_out())
    inputs_iso_encoded = pd.concat([one_hot_encoded_df, inputs_iso[continuous].reset_index(drop=True)], axis=1)
    inputs_iso_encoded_array = StandardScaler().fit_transform(inputs_iso_encoded)
    clf = IsolationForest(contamination=contamination, random_state=random_state)
    clf.fit(inputs_iso_encoded_array)
    outliers = clf.predict(inputs_iso_encoded_array)
    return np.flatnonzero(outliers == -1).tolist()


def missing_row_report(data: pd.DataFrame, missrow: int = 3) -> list[Any]:
    missing = data[PRICES].isnull().sum(axis=1)
    return data.index[missing > missrow].tolist()


def missing_col_report(data: pd.DataFrame, misscol: float = 20) -> list[str]:
    percentage = data.isnull().mean() * 100
    return percentage[percentage > misscol].index.tolist()


def _objects(X: pd.DataFrame) -> pd.DataFrame:
    return X.astype({c: object for c in X.columns if pd.api.types.is_string_dtype(X[c])})


class AuthorPrepare(BaseEstimator, TransformerMixin):
    """Cells 2–32: the author's preparation, fitted on the training rows; rows dropped in fit."""

    def __init__(self, random_state: int = FOREST_SEED) -> None:
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorPrepare":
        X = initial_preproc(_objects(X))
        self.screened_ = feature_screening(X, min_cv=0.1, mode_threshold=99, distinct_threshold=90)
        X = logical_range_handling(X.drop(self.screened_, axis=1))
        outliers = outlier_positions(X, self.random_state)
        X = X.drop(X.index[outliers])
        X = X.drop(missing_row_report(X, missrow=3))
        self.sparse_ = missing_col_report(X, misscol=20)
        X = X.drop(self.sparse_, axis=1)
        self.continuous_ = X.select_dtypes(exclude=['object', 'category']).columns.tolist()
        self.categorical_ = X.select_dtypes(include=['object', 'category']).columns.tolist()
        self.knn_ = KNNImputer().fit(X[self.continuous_])
        self.mode_ = SimpleImputer(strategy='most_frequent').fit(X[self.categorical_])
        X[self.continuous_] = self.knn_.transform(X[self.continuous_])
        self.power_ = {}
        for feature in self.continuous_:
            method = 'yeo-johnson' if (X[feature] <= 0).any() else 'box-cox'
            self.power_[feature] = PowerTransformer(method=method, standardize=False).fit(X[[feature]])
        # Cell 32 takes the transformed set by position: after the prepared columns come
        # one ChiMerge column, then one transformed column, per numeric column.
        table = (list(X.columns) + [f"{c}_cat_cm" for c in self.continuous_]
                 + [f"{c}_transformed" for c in self.continuous_])
        self.transformed_ = table[34:]
        self.kept_ = X.index
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = initial_preproc(_objects(X)).drop(self.screened_, axis=1)
        X = logical_range_handling(X).drop(self.sparse_, axis=1)
        X[self.continuous_] = self.knn_.transform(X[self.continuous_])
        X[self.categorical_] = self.mode_.transform(X[self.categorical_])
        for feature, transformer in self.power_.items():
            X[f"{feature}_transformed"] = transformer.transform(X[[feature]])
        return pd.concat([X[self.categorical_], X[self.transformed_]], axis=1)


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    preprocessor = ColumnTransformer(transformers=[
        ('num', Pipeline(steps=[('scaler', StandardScaler())]), make_column_selector(pattern='_transformed$')),
        ('nom', Pipeline(steps=[
            ('encoder', OneHotEncoder(drop='first', handle_unknown='ignore', sparse_output=False)),
            ('scaler', StandardScaler())]), make_column_selector(dtype_include=object))],
        remainder='passthrough')
    model = DecisionTreeClassifier(criterion='entropy', max_depth=6, min_samples_split=5, min_samples_leaf=20,
                                   min_weight_fraction_leaf=0.0, random_state=TREE_SEED,
                                   min_impurity_decrease=0.0, class_weight='balanced', ccp_alpha=0.0)
    return Pipeline([("prepare", AuthorPrepare()), ("preprocessor", preprocessor), ("model", model)])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    seeds = {"prepare__random_state": FOREST_SEED + model_seed, "model__random_state": TREE_SEED + model_seed}
    pipeline.set_params(**{k: v for k, v in seeds.items() if k in pipeline.get_params()})
    features = frame.drop(columns=[TARGET]).set_index(ID, drop=False).drop(columns=[ID])
    X_train, _, y_train, _ = train_test_split(features.loc[~test], frame.loc[~test, TARGET].to_numpy(),
                                              test_size=0.30, random_state=AUTHOR_SPLIT_SEED)
    y_train = pd.Series(y_train, index=X_train.index).astype(int)
    if "prepare" in pipeline.named_steps:
        prepare, rest = pipeline.named_steps["prepare"], pipeline[1:]
        prepare.fit(X_train, y_train)
        kept = prepare.kept_
        rest.fit(prepare.transform(X_train.loc[kept]), y_train.loc[kept])
        probabilities = rest.predict_proba(prepare.transform(features.loc[test]))[:, 1]
    else:
        pipeline.fit(X_train, y_train)
        probabilities = pipeline.predict_proba(features.loc[test])[:, 1]
    metric = roc_auc_score(frame.loc[test, TARGET], probabilities)
    labels = kaggle.labels_at_share(probabilities, float(frame.loc[~test, TARGET].mean()))
    return RunResult(float(metric), frame.index[test].to_numpy(), labels)
