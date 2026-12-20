"""CES adapter: Kaggle kernel iamtalos/machine-learning-end-to-end (E70, 01.11.2026).

shelter-animal-outcomes: the outcome of an animal leaving the shelter, five classes,
scored by multiclass log loss. The notebook's final model re-expressed as a scikit-learn
Pipeline; the notebook is not executed. Cell numbers are those of the .ipynb.

  features — DataProcessing of cell 13 with the transformDict of cell 15, run as cell 16
             runs it: preprocess_dataset (rows sorted by DateTime, Name turned into
             HAS_NAME/NO_NAME, AgeuponOutcome into days), feature_engineering (Breed
             without " Mix" and after "/", Color before "/", month, day, week of year,
             day of week, part of the day, AnimalType joined with Breed, Color,
             Breed+Color, Sex, Name and part of the day, 50 equal age bins),
             process_dataset (one-hot of Name and SexuponOutcome dropping the first
             level, pd.Categorical codes for the rest, part of the day in the author's
             order) and impute (gaps → -1). The author runs it on train and test apart,
             so the holdout gets its own category codes and its own age bins (cell 16,
             mode='test'); the step therefore learns nothing in fit and derives
             everything from the rows it is given — kept as written. It returns the
             rows in date order, as the author trains on them.
  model    — the ten columns of cell 46 in the author's order; the grid of cell 47
             (max_depth 5–7, min_samples_leaf 4–5, n_estimators 500–950 by 50, 60
             combinations, shuffled), each a RandomForestClassifier(oob_score=True,
             max_features='log2') fitted on the first 80 % of the date-ordered training
             rows and scored by the author's log loss (cell 9: rows normalised, clipped
             to [1e-15, 1 − 1e-15]) on the last 20 % (cell 13 train_cv_split, cell 48);
             the best combination (the last one to improve, cell 50) refitted on all
             training rows (cell 52, the notebook's only submission).

Not carried over: EDA and plots (cells 11, 12, 21–33, 39), the base forest (cells 37–38;
not submitted), the random feature-combination search (cells 42–44; cell 46 overwrites
its result with a fixed list), the CV report of the chosen model (cell 51), the
submission file (cell 52 end) and partial dependence plots (cells 54–55).

Seeds: the author seeds nothing — neither the forests nor the shuffle of the grid
(cell 47 `sample(frac=1)`). Here both take the run's model seed (`random_state`); the
shuffle matters only for exact ties of the CV log loss.

MODEL_PARAMS: the forest's depth and leaf size are searched inside fit, out of mpfi's
sight; `max_depth` and `min_samples_leaf` are the lower ends of the author's grids (5 and
4), the grids keep their widths (3 and 2 values).

Behaviour on today's libraries (20.10/7), the same as the E71 check gives the original:
`df['Name'].fillna(..., inplace=True)` no longer writes through to the frame under
copy-on-write, so the gaps are filled by assignment, as the author's pandas 1.0 did;
`dt.weekofyear` (removed) is `dt.isocalendar().week`; one-hot columns are bool, not
uint8, which the forest reads as the same 0/1.

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), a fifth of
the rows stratified by OutcomeType; metric multiclass log loss as the author computes it
(cell 9); predictions are the class of highest probability, in the frame's row order.
"""

import os
import re
from itertools import product
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "iamtalos/machine-learning-end-to-end"
COMPETITION = "shelter-animal-outcomes"
TASK = "multiclass"
TARGET = "OutcomeType"
METRIC = "mlogloss"
MSS_COLUMNS = ("DateTime", "Name", "SexuponOutcome")  # 20.10/4
MODEL_PARAMS = ("max_depth", "min_samples_leaf")
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))

TRANSFORM = {
    'Name': ('OHE_DROP', None),
    'AnimalType': ('LE_N', None),
    'SexuponOutcome': ('OHE_DROP', None),
    'AgeuponOutcomeDays': ('ORIGNAL', None),
    'Breed': ('LE_N', None),
    'Color': ('LE_N', None),
    'Month': ('ORIGNAL', None),
    'Day': ('ORIGNAL', None),
    'WeekOfYear': ('ORIGNAL', None),
    'DayOfWeek': ('ORIGNAL', None),
    'DayType': ('LE_O', ['Morning', 'Noon', 'Eevening', 'Night']),
    'AnimalType_Breed': ('LE_N', None),
    'AnimalType_Color': ('LE_N', None),
    'AnimalType_Breed_Color': ('LE_N', None),
    'AnimalType_SexuponOutcome': ('LE_N', None),
    'AnimalType_Name': ('LE_N', None),
    'AnimalType_DayType': ('LE_N', None),
    'AgeGroup': ('LE_N', None),
}
FEATURES = ['AgeGroup', 'AgeuponOutcomeDays', 'AnimalType_Color', 'AnimalType_Name', 'AnimalType',
            'AnimalType_Breed', 'DayType', 'SexuponOutcome_Unknown', 'SexuponOutcome_Neutered Male',
            'SexuponOutcome_Spayed Female']


def _age_days(x: Any) -> float | int | None:
    x = str(x)
    if x == 'nan':
        return np.nan
    elif 'year' in x:
        return int(x.split(' ')[0]) * 365
    elif 'month' in x:
        return int(x.split(' ')[0]) * 30
    elif 'day' in x:
        return int(x.split(' ')[0]) * 1
    return None


def _hour_of_day(x: int) -> str | None:
    if x < 12:
        return 'Morning'
    elif x >= 12 and x < 17:
        return 'Noon'
    elif x >= 17 and x < 20:
        return 'Eevening'
    elif x >= 20:
        return 'Night'
    return None


def _preprocess(df: pd.DataFrame) -> pd.DataFrame:
    df['DateTime'] = pd.to_datetime(df['DateTime'])
    df.sort_values('DateTime', inplace=True)
    _nonnan_idx = df.loc[~df.Name.isna()].index
    df.loc[_nonnan_idx, 'Name'] = ['HAS_NAME'] * df.Name[~df.Name.isna()].shape[0]
    df['Name'] = df['Name'].fillna('NO_NAME')
    df['AgeuponOutcome'] = df.AgeuponOutcome.apply(lambda x: _age_days(x))
    df.rename(columns={'AgeuponOutcome': 'AgeuponOutcomeDays'}, inplace=True)
    return df


def _feature_engineering(df: pd.DataFrame) -> pd.DataFrame:
    df.Breed = df.Breed.apply(lambda x: re.sub(' Mix', '', x))
    df.Breed = df.Breed.apply(lambda x: x.split('/')[0])
    df.Color = df.Color.apply(lambda x: x.split('/')[0])
    df['Month'] = df['DateTime'].dt.month
    df['Day'] = df['DateTime'].dt.day
    df['WeekOfYear'] = df['DateTime'].dt.isocalendar().week.astype('int64')
    df['DayOfWeek'] = df['DateTime'].dt.dayofweek
    df['DayType'] = pd.to_datetime(df['DateTime']).dt.hour.apply(lambda x: _hour_of_day(x))
    df.drop(['DateTime'], axis=1, inplace=True)
    df['AnimalType_Breed'] = df.apply(lambda x: x.AnimalType + '_' + x.Breed, axis=1)
    df['AnimalType_Color'] = df.apply(lambda x: x.AnimalType + '_' + x.Color, axis=1)
    df['AnimalType_Breed_Color'] = df.apply(lambda x: x.AnimalType_Breed + '_' + x.Color, axis=1)
    df['AnimalType_SexuponOutcome'] = df.apply(
        lambda x: np.nan if pd.isna(x.SexuponOutcome) else x.AnimalType + '_' + x.SexuponOutcome, axis=1)
    df['AnimalType_Name'] = df.apply(lambda x: x.AnimalType + '_' + x.Name, axis=1)
    df['AnimalType_DayType'] = df.apply(lambda x: x.AnimalType + '_' + x.DayType, axis=1)
    df['AgeGroup'] = pd.cut(df.AgeuponOutcomeDays.fillna(0), bins=50)
    return df


def _process(df: pd.DataFrame) -> pd.DataFrame:
    for key, (kind, param) in TRANSFORM.items():
        if kind == 'OHE_DROP':
            _dummies = pd.get_dummies(df[[key]].copy(), prefix=[key], prefix_sep='_',
                                      columns=[key], drop_first=True)
            df[_dummies.columns] = _dummies
            df.drop(key, axis=1, inplace=True)
        elif kind == 'LE_O':
            df[key] = pd.Categorical(df[key], categories=param).codes
        elif kind == 'LE_N':
            df[key] = pd.Categorical(df[key]).codes
    df.fillna(-1, inplace=True)
    return df


class AuthorFeatures(BaseEstimator, TransformerMixin):
    """Cells 13–16 on the rows given, each part on its own; rows come back in date order."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorFeatures":
        self.columns_ = list(X.columns)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.drop(columns=['AnimalID', TARGET], errors='ignore').copy()
        return _process(_feature_engineering(_preprocess(df)))


def author_logloss(y: np.ndarray, proba: np.ndarray, classes: np.ndarray) -> float:
    """Cell 9, calcLogLossError."""
    p = proba / proba.sum(axis=1, keepdims=True)
    p = np.log(np.clip(p, 1e-15, 1 - 1e-15))
    column = pd.Index(classes).get_indexer(y)
    return float(-p[np.arange(len(y)), column].sum() / len(y))


class SearchedForest(ClassifierMixin, BaseEstimator):
    """Cells 46–52: the grid of cell 47 on the author's date split, the best refitted on all rows."""

    def __init__(self, max_depth: int = 5, min_samples_leaf: int = 4, n_estimators: int = 500,
                 cv_ratio: float = 0.2, random_state: int = 0) -> None:
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.n_estimators = n_estimators
        self.cv_ratio = cv_ratio
        self.random_state = random_state

    def _forest(self, hparams: dict[str, Any]) -> RandomForestClassifier:
        model = RandomForestClassifier(oob_score=True, max_features='log2', n_jobs=N_JOBS,
                                       random_state=self.random_state)
        return model.set_params(**hparams)

    def fit(self, X: pd.DataFrame, y: Any) -> "SearchedForest":
        X = X[FEATURES]
        y = np.asarray(y)
        upto = int(X.shape[0] * self.cv_ratio)
        X_fit, X_cv, y_fit, y_cv = X[:-upto], X[-upto:], y[:-upto], y[-upto:]
        grid = [np.arange(self.max_depth, self.max_depth + 3, 1).astype(int),
                np.arange(self.min_samples_leaf, self.min_samples_leaf + 2, 1).astype(int),
                np.arange(self.n_estimators, self.n_estimators + 500, 50).astype(int)]
        combos = pd.DataFrame(list(product(*grid)))
        combos.columns = ['max_depth', 'min_samples_leaf', 'n_estimators']
        combos = combos.sample(frac=1, random_state=self.random_state)
        best, self.best_params_ = 99999.0, {}
        for _, row in combos.iterrows():
            hparams = row.to_dict()
            hparams['max_depth'] = int(hparams['max_depth'])
            hparams['n_estimators'] = int(hparams['n_estimators'])
            model = self._forest(hparams).fit(X_fit, y_fit)
            score = author_logloss(y_cv, model.predict_proba(X_cv), model.classes_)
            if score < best:
                best, self.best_params_ = score, hparams
        self.cv_logloss_ = best
        self.model_ = self._forest(self.best_params_).fit(X, y)
        self.classes_ = self.model_.classes_
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return self.model_.predict_proba(X[FEATURES])

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.classes_[self.predict_proba(X).argmax(axis=1)]


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    return Pipeline([("features", AuthorFeatures()), ("model", SearchedForest())])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    train, held = frame.loc[~test], frame.loc[test]
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    prepare, model = pipeline[:-1], pipeline.steps[-1][1]
    fit_rows = prepare.fit_transform(train.drop(columns=[TARGET]))
    model.fit(fit_rows, train[TARGET].loc[fit_rows.index].to_numpy())
    held_rows = prepare.transform(held.drop(columns=[TARGET])).loc[held.index]
    probabilities = model.predict_proba(held_rows)
    metric = author_logloss(held[TARGET].to_numpy(), probabilities, model.classes_)
    predicted = model.classes_[probabilities.argmax(axis=1)]
    return RunResult(metric, held.index.to_numpy(), predicted)
