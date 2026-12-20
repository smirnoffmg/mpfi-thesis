"""CES adapter: Kaggle kernel ispritchin/shelter (E70, 05.11.2026).

shelter-animal-outcomes: the outcome of an animal leaving the Austin shelter (five
classes). The notebook's submitted model re-expressed as a scikit-learn Pipeline; the
notebook is not executed. Cell numbers are those of shelter.ipynb.

  features — DateTime parsed with the author's strict format '%Y-%m-%d %H:%M:%S'
             (cell 9; pandas 3 has no date_parser, pd.to_datetime with the same format
             raises on a string that does not match, as strptime did), then the author's
             feature functions kept as written (cells 1, 16, 20, 24, 27, 30, 32, 38, 41):
             sex and neuter flags, IsDog, first and second colour, name length, date parts
             (year, season, weekday, weekend, hour, ISO week, month), age in years, mixed
             breed.
  prepare  — the author's ColumnTransformer (cell 48): most-frequent fill of the three
             sex flags through float and back to bool, mean fill of the age, 0 for a
             missing name length, the rest passed through; the frame rebuilt with the
             author's column names (create_df_from_column_transformer, cell 48) and the
             eight selected features of cell 54, in that order. Fitted on the training
             part only, as the author fits it on train and transforms the test (cells 49, 51).
  model    — GradientBoostingClassifier with default settings (cell 61), fitted on the
             whole training part; the submission is its predict_proba (cell 62).
             The author leaves random_state unset; it takes the run's model seed (01.11 a).

Not carried over: plots and displays (cells 7, 10–14, 17, 19, 21, 22, 25, 28, 33–36, 39,
45, 46, 50, 52, 55, 58, 63); the validation split and the 500-tree model scored on it
(cells 57, 59, 60), whose output never reaches the submission; the label encoding of
cell 56 (GradientBoostingClassifier encodes the same sorted labels itself); the
submission file (cells 64, 65).

Behaviour on today's libraries (20.10/7), the same as the E71 check gives the original:
strings are pandas 3 `str` columns, on which `str.contains` gives False for a missing
value (object columns gave NaN), so the most-frequent fill of the sex flags never sees
a gap; the data has one such row (A667395, training part).

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`, stratified
fifth), metric multi-class log loss as the competition scores it; predictions are the
labels of the highest probability, compared by hand (compare.py has no mlogloss).
"""

from datetime import datetime  # noqa: F401  (the author's import, cell 5)
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import log_loss
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "ispritchin/shelter"
COMPETITION = "shelter-animal-outcomes"
TASK = "multiclass"
TARGET = "OutcomeType"
METRIC = "mlogloss"
MSS_COLUMNS = ("DateTime", "Name", "SexuponOutcome")  # 20.10/4
SPLIT_SEED = kaggle.SPLIT_SEED
DATE_FORMAT = '%Y-%m-%d %H:%M:%S'

SELECTED_FEATURES = [
    "IsIntact", "IsUnknown", "IsDog", "NameLen",
    "DateTime_week", "AgeuponOutcome_years", "DateTime_weekday", "DateTime_hour"
]
BOOL_IMPUTTER_COLS = ["IsMale", "IsIntact", "IsUnknown"]


class DatePartExtractor:
    @staticmethod
    def extract(series: pd.Series, date_parts: list[str] = ["year", "month", "day"]) -> pd.DataFrame:
        parts = []
        colnames = []
        if "season" in date_parts:
            parts.append(series.dt.month.map(DatePartExtractor.month_number_to_season_name))
            colnames.append(series.name + "_season")
        if "year" in date_parts:
            parts.append(series.dt.year)
            colnames.append(series.name + "_year")
        if "month" in date_parts:
            parts.append(series.dt.month)
            colnames.append(series.name + "_month")
        if "week" in date_parts:
            parts.append(series.dt.isocalendar().week)
            colnames.append(series.name + "_week")
        if "day" in date_parts:
            parts.append(series.dt.day)
            colnames.append(series.name + "_day")
        if "daypart" in date_parts:
            parts.append(series.dt.hour.map(DatePartExtractor.hour_number_to_day_part))
            colnames.append(series.name + "_daypart")
        if "hour" in date_parts:
            parts.append(series.dt.hour)
            colnames.append(series.name + "_hour")
        if "weekday" in date_parts:
            parts.append(series.dt.weekday)
            colnames.append(series.name + "_weekday")
        if "weekend" in date_parts:
            parts.append(series.dt.weekday.isin([5, 6]))
            colnames.append(series.name + "_weekend")

        return pd.DataFrame(dict(zip(colnames, parts)))

    @staticmethod
    def hour_number_to_day_part(n_hour: int) -> Any:
        if n_hour < 6 or n_hour >= 22:
            return "midnight"
        if n_hour < 12:
            return "morning"
        if n_hour < 18:
            return "afternoon"
        if n_hour < 22:
            return "evening"

        return np.nan

    @staticmethod
    def month_number_to_season_name(x: int) -> Any:
        if x in [12, 1, 2]:
            return "Winter"
        if x in [3, 4, 5]:
            return "Spring"
        if x in [6, 7, 8]:
            return "Summer"
        if x in [9, 10, 11]:
            return "Autumn"

        return np.nan


def bread_outcome_features(df: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({
        "IsMix or MultBreeds": df["Breed"].str.contains("Mix") | df["Breed"].str.contains("/")
    })


def seupon_outcome_features(df: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({
        "IsMale": df["SexuponOutcome"].str.contains("Male"),
        "IsIntact": df["SexuponOutcome"].str.contains("Intact"),
        "IsUnknown": df["SexuponOutcome"].str.contains("Unknown")
    })


def animal_type_feature(df: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({
        "IsDog": df["AnimalType"].str.contains("Dog")
    })


def color_features(df: pd.DataFrame) -> pd.DataFrame:
    def get_second_color(x: list[str]) -> str:
        return x[1] if len(x) == 2 else "Absent"

    s = df.Color

    return pd.DataFrame({
        "FirstColor": s.str.split("/").map(lambda x: x[0]),
        "SecondColor": s.str.split("/").map(get_second_color),
        "IsMultiColor": s.str.contains("/") | (s == "Tricolor")
    })


def name_feature(df: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({
        "NameLen": df["Name"].str.len()
    })


def datetime_features(df: pd.DataFrame) -> pd.DataFrame:
    return DatePartExtractor.extract(df["DateTime"],
                                     ["year", "season", "weekday", "weekend",
                                      "hour", "week", "month"])


def string_to_day(x: Any) -> Any:
    try:
        value, duration = x.split()
        value = int(value)
    except:  # noqa: E722  (the author's bare except: a missing age becomes NaN)
        return np.nan

    if "year" in duration:
        return value
    elif "month" in duration:
        return value / 12
    elif "week" in duration:
        return value / 52.1429
    elif "day" in duration:
        return value / 365.25
    else:
        return np.nan


def ageupon_outcome_feature(df: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({
        "AgeuponOutcome_years": df["AgeuponOutcome"].map(string_to_day)
    })


def transform_df(df: pd.DataFrame) -> pd.DataFrame:
    df = df.assign(DateTime=pd.to_datetime(df["DateTime"], format=DATE_FORMAT))
    transformers = [
        seupon_outcome_features,
        animal_type_feature,
        color_features,
        name_feature,
        datetime_features,
        ageupon_outcome_feature,
        bread_outcome_features
    ]

    return pd.concat([transformer(df) for transformer in transformers], axis=1)


def to_float(x: Any) -> pd.DataFrame:
    return pd.DataFrame(x).astype('float32')


def to_bool(x: Any) -> pd.DataFrame:
    return pd.DataFrame(x).astype(bool)


def get_column_names_from_ColumnTransformer(column_transformer: ColumnTransformer) -> list[str]:
    col_name: list[str] = []
    for transformer_in_columns in column_transformer.transformers_[:-1]:
        raw_col_name = transformer_in_columns[2]
        if isinstance(transformer_in_columns[1], Pipeline):
            transformer = transformer_in_columns[1].steps[-1][1]
        else:
            transformer = transformer_in_columns[1]
        try:
            names = transformer.get_feature_names()
        except AttributeError:
            names = raw_col_name
        if isinstance(names, np.ndarray):
            col_name += names.tolist()
        elif isinstance(names, list):
            col_name += names
        elif isinstance(names, str):
            col_name.append(names)
    return col_name


def author_preprocessor() -> ColumnTransformer:
    bool_imputter = Pipeline([
        ("change_type", FunctionTransformer(to_float)),
        ("bool_freq_imputter", SimpleImputer(strategy="most_frequent")),
        ("change_type2", FunctionTransformer(to_bool))
    ])
    return ColumnTransformer([
        ('bool', bool_imputter, BOOL_IMPUTTER_COLS),
        ('numeric', SimpleImputer(), ["AgeuponOutcome_years"]),
        ('name', SimpleImputer(strategy="constant", fill_value=0), ["NameLen"]),
    ], remainder="passthrough")


class AuthorFrame(BaseEstimator, TransformerMixin):
    """Cells 48–54: the ColumnTransformer, its output named as the author names it, the selected columns."""

    def __init__(self, preprocessor: ColumnTransformer | None = None,
                 columns: list[str] | None = None) -> None:
        self.preprocessor = preprocessor
        self.columns = columns

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorFrame":
        self.preprocessor_ = (self.preprocessor or author_preprocessor()).fit(X)
        self.train_columns_ = list(X.columns)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        data = self.preprocessor_.transform(X)
        cn = get_column_names_from_ColumnTransformer(self.preprocessor_)
        colnames = cn + [x for x in self.train_columns_ if x not in cn]
        return pd.DataFrame(data, columns=colnames)[self.columns or SELECTED_FEATURES]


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
        ("features", FunctionTransformer(transform_df)),
        ("prepare", AuthorFrame(author_preprocessor(), list(SELECTED_FEATURES))),
        ("model", GradientBoostingClassifier()),
    ])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    features = frame.drop(columns=[TARGET])
    pipeline.fit(features.loc[~test], frame.loc[~test, TARGET])
    probabilities = pipeline.predict_proba(features.loc[test])
    classes = pipeline.classes_
    metric = log_loss(frame.loc[test, TARGET], probabilities, labels=classes)
    return RunResult(
        float(metric), frame.index[test].to_numpy(), classes[probabilities.argmax(axis=1)]
    )
