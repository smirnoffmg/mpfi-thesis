"""CES adapter: Kaggle kernel aditya1702/data-pipeline-186-features-bayes-optimized-lgb (E70, 01.11.2026).

costa-rican-household-poverty-prediction: the poverty level of a household, scored on
heads of household. The author already wrote a scikit-learn Pipeline (cell 14); its
steps are carried over as written, the notebook is not executed. Cell numbers are those
of the .ipynb.

  reading  — `index_col=0` of cell 2: Id is the index, not a feature; Target is the
             label (cell 5). Done in `run`, which hands the pipeline the other columns
             in the order of train.csv.
  impute   — MissingValuesImputer (cell 7): v18q1, v2a1, rez_esc filled with 0;
             a missing meaneduc becomes the mean schooling (escolari) of the
             household's rows that miss it, SQBmeaned its square.
  encode   — CategoricalVariableTransformer (cell 8): dependency = sqrt(SQBdependency),
             edjefe/edjefa "no"/"yes" → 0/1 and to int, idhogar label encoded within
             the part it is given.
  drop     — UnnecessaryColumnsRemoverTransformer (cell 9): the author's fixed list
             plus every column whose name contains SQB, epared, etecho, eviv, instlevel,
             pared, piso, techo, abastagua, elimbasu or tipoviv, found at fit.
  features — FeatureEngineeringTransformer (cell 11): 22 per-room, per-bedroom and
             per-person ratios; mean, max, min, sum and population std of 19 individual
             flags and of escolari and age over the household, joined back to its rows;
             then the parentesco columns not containing "parentesco1" and idhogar are
             dropped (parentesco10–12 contain it and stay — kept as written).
  model    — LGBClassifierCV as cell 14 configures it (cell 12, use_train_test_split
             branch): fitted on heads of household only (parentesco1 == 1, then dropped),
             Target − 1; the heads are split 90/10 by train_test_split(random_state=0),
             unstratified, and one LGBMClassifier (dart, multiclassova, balanced class
             weights, random_state 0; cell 13) with the hard-coded result of the
             author's Bayesian search (num_leaves 19, feature_fraction 0.1068,
             bagging_fraction 0.8, max_depth 9, lambda_l1 5, lambda_l2 3, min_split_gain
             0.1, min_child_weight 50, colsample_bytree 0.7, min_child_samples 65,
             subsample 1.0; cell 12) is fitted on the 90 % with the 10 % as the
             early-stopping set (400 rounds on macro F1, cell 13). The tenth stays out of
             training, as in the notebook. Prediction: the mean of the one estimator's
             labels as int, + 1 (cells 12, 14).

Not carried over: the random and Bayesian search code (cell 12, `find_best_params_`, the
author commented its call out and hard-codes its result), the k-fold branch (switched off
in cell 14), ReverseOHETransformer (cell 10, defined but not in the pipeline), the
prints, the head of the data (cell 4), the pickle of the parameters and the submission
file (cell 14).

Behaviour on today's libraries (20.10/7), the same as the E71 check gives the original:
LightGBM 4 hands a custom metric the predictions as an (n, classes) matrix, where the
author's LightGBM handed a flat class-major vector; the author's reshape(classes, -1)
is that vector, so here it is the matrix transposed. LightGBM ignores early stopping in
dart mode (a warning in both versions), so all 100 trees grow and the metric changes
nothing. `silent` is gone from LightGBM 4; verbose=-1 instead. The household aggregates
have two-level column names; the author's pandas joined them to the flat frame as tuple
names (with a warning), pandas 3 refuses, and LightGBM 4 refuses commas and quotes in
feature names, so they are flattened to "<column>_<statistic>" in the same order; names
reach nothing but the booster's feature list.

Evaluation: the competition's holdout is a fifth of the households, whole (20.10/9);
the pipeline predicts every row of it, as the author's predicts the test file; macro F1
and predictions on its heads of household, as the competition scores them.
"""

import os
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "aditya1702/data-pipeline-186-features-bayes-optimized-lgb"
COMPETITION = "costa-rican-household-poverty-prediction"
TASK = "ordinal"
TARGET = "Target"
GROUP = "idhogar"
METRIC = "macro_f1"
MSS_COLUMNS = ("meaneduc", "SQBmeaned", "SQBdependency")  # 20.10/4, group key excluded
# The LightGBM settings live inside the wrapper; mpfi moves them by name (PPS).
MODEL_PARAMS = ("max_depth", "min_child_samples")
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))

UNNECESSARY = ['r4t3', 'tamhog', 'tamviv', 'hogar_total', 'v18q', 'v14a', 'agesq',
               'mobilephone', 'energcocinar1', 'sanitario6', 'estadocivil7', 'lugar1', 'area1',
               'female']
UNNECESSARY_PARTS = ['SQB', 'epared', 'etecho', 'eviv', 'instlevel', 'pared', 'piso', 'techo',
                     'abastagua', 'elimbasu', 'tipoviv']
INDIVIDUAL_BOOLEAN = ['dis', 'male', 'estadocivil1', 'estadocivil2', 'estadocivil3', 'estadocivil4',
                      'estadocivil5', 'estadocivil6', 'parentesco1', 'parentesco2', 'parentesco3',
                      'parentesco4', 'parentesco5', 'parentesco6', 'parentesco7', 'parentesco8',
                      'parentesco9', 'parentesco10', 'parentesco11']
INDIVIDUAL_ORDERED = ['escolari', 'age']
LGB_PARAMS = {'boosting_type': 'dart', 'class_weight': 'balanced', 'objective': 'multiclassova',
              'metric': None, 'verbose': -1}
BAYES_PARAMS = {'num_leaves': 19, 'feature_fraction': 0.10676970062446138, 'bagging_fraction': 0.8,
                'max_depth': 9, 'lambda_l1': 5.0, 'lambda_l2': 2.999999999999948,
                'min_split_gain': 0.1, 'min_child_weight': 49.999999999999986,
                'colsample_bytree': 0.7, 'min_child_samples': 65, 'subsample': 1.0}


class MissingValuesImputer(BaseEstimator, TransformerMixin):
    """Cell 7."""

    def __init__(self, impute_zero_columns: tuple[str, ...] = ('v18q1', 'v2a1', 'rez_esc')) -> None:
        self.impute_zero_columns = impute_zero_columns

    def fit(self, X: pd.DataFrame, y: Any = None) -> "MissingValuesImputer":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        for column in self.impute_zero_columns:
            X[column] = X[column].fillna(0)
        missing = X[pd.isnull(X['meaneduc'])]
        mean_escolari = dict(missing.groupby('idhogar')['escolari'].apply(np.mean))
        for row_index in missing.index:
            row_idhogar = X.at[row_index, 'idhogar']
            X.at[row_index, 'meaneduc'] = mean_escolari[row_idhogar]
            X.at[row_index, 'SQBmeaned'] = np.square(mean_escolari[row_idhogar])
        return X


class CategoricalVariableTransformer(BaseEstimator, TransformerMixin):
    """Cell 8."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "CategoricalVariableTransformer":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        X['dependency'] = np.sqrt(X['SQBdependency'])
        X.loc[X['edjefe'] == 'no', 'edjefe'] = '0'
        X.loc[X['edjefe'] == 'yes', 'edjefe'] = '1'
        X.loc[X['edjefa'] == 'no', 'edjefa'] = '0'
        X.loc[X['edjefa'] == 'yes', 'edjefa'] = '1'
        X['edjefa'] = X['edjefa'].astype(int)
        X['edjefe'] = X['edjefe'].astype(int)
        X['idhogar'] = LabelEncoder().fit_transform(X['idhogar'])
        return X


class UnnecessaryColumnsRemover(BaseEstimator, TransformerMixin):
    """Cell 9: the list is completed from the columns seen at fit."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "UnnecessaryColumnsRemover":
        self.columns_ = list(UNNECESSARY)
        for part in UNNECESSARY_PARTS:
            self.columns_.extend(col for col in X.columns.tolist() if part in col)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return X.drop(self.columns_, axis=1)


def _std_0(x: pd.Series) -> float:
    return x.std(ddof=0)


class FeatureEngineering(BaseEstimator, TransformerMixin):
    """Cell 11."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "FeatureEngineering":
        self.drop_ = [[col for col in X.columns.tolist() if 'parentesco' in col and 'parentesco1' not in col],
                      ['idhogar']]
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        X['rent_per_room'] = X['v2a1'] / X['rooms']
        X['adults_per_room'] = X['hogar_adul'] / X['rooms']
        X['males_per_room'] = X['r4h3'] / X['rooms']
        X['females_per_room'] = X['r4m3'] / X['rooms']
        X['children_per_room'] = X['hogar_nin'] / X['rooms']
        X['humans_per_room'] = X['hhsize'] / X['rooms']
        X['beds_per_room'] = X['bedrooms'] / X['rooms']
        X['adults_per_bedroom'] = X['hogar_adul'] / X['bedrooms']
        X['males_per_bedroom'] = X['r4h3'] / X['bedrooms']
        X['females_per_bedroom'] = X['r4m3'] / X['bedrooms']
        X['children_per_bedroom'] = X['hogar_nin'] / X['bedrooms']
        X['humans_per_bedroom'] = X['hhsize'] / X['bedrooms']
        X['persons12less_fraction'] = (X['r4h1'] + X['r4m1']) / X['hhsize']
        X['males12plus_fraction'] = X['r4h2'] / X['hhsize']
        X['total_males_fraction'] = X['r4h3'] / X['hhsize']
        X['females12plus_fraction'] = X['r4m2'] / X['hhsize']
        X['all_females_fraction'] = X['r4m3'] / X['hhsize']
        X['rent_per_person'] = X['v2a1'] / X['hhsize']
        X['mobiles_per_person'] = X['qmobilephone'] / X['hhsize']
        X['tablets_per_person'] = X['v18q1'] / X['hhsize']
        X['mobiles_per_male'] = X['qmobilephone'] / X['r4h3']
        X['tablets_per_male'] = X['v18q1'] / X['r4h3']
        grouped = X.groupby('idhogar')[INDIVIDUAL_BOOLEAN + INDIVIDUAL_ORDERED]
        grouped = grouped.agg(['mean', 'max', 'min', 'sum', _std_0])
        grouped.columns = pd.Index(['_'.join(c) for c in grouped.columns])
        X = X.join(grouped, on='idhogar')
        for cols in self.drop_:
            X = X.drop(cols, axis=1)
        return X


def _macro_f1(truth: np.ndarray, predictions: np.ndarray) -> tuple[str, float, bool]:
    pred_labels = np.asarray(predictions).T.argmax(axis=0)
    return ('macroF1', f1_score(truth, pred_labels, average='macro'), True)


class HeadsLGBM(ClassifierMixin, BaseEstimator):
    """Cell 12, use_train_test_split branch: one LightGBM on 90 % of the heads of household."""

    def __init__(self, random_state: int = 0, valid_random_state: int = 0, max_depth: int = 9,
                 min_child_samples: int = 65) -> None:
        self.random_state = random_state
        self.valid_random_state = valid_random_state
        self.max_depth = max_depth
        self.min_child_samples = min_child_samples

    def fit(self, X: pd.DataFrame, y: Any) -> "HeadsLGBM":
        heads = (X['parentesco1'] == 1).to_numpy()
        X = X[heads].drop(['parentesco1'], axis=1)
        y = pd.Series(np.asarray(y)[heads] - 1, index=X.index)
        self.classes_ = np.unique(y)
        x_train, x_val, y_train, y_val = train_test_split(X, y, test_size=0.1,
                                                          random_state=self.valid_random_state)
        params = {**BAYES_PARAMS, 'max_depth': self.max_depth, 'min_child_samples': self.min_child_samples}
        self.model_ = lgb.LGBMClassifier(**LGB_PARAMS, random_state=self.random_state, n_jobs=N_JOBS)
        self.model_.set_params(**params)
        self.model_.fit(x_train, y_train, eval_set=[(x_train, y_train), (x_val, y_val)],
                        eval_names=['train', 'validation'], eval_metric=_macro_f1,
                        categorical_feature='auto',
                        callbacks=[lgb.early_stopping(400, verbose=False)])
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        X = X.drop(['parentesco1'], axis=1)
        return np.mean([self.model_.predict(X)], axis=0).astype(int)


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
        ("impute", MissingValuesImputer()),
        ("encode", CategoricalVariableTransformer()),
        ("drop", UnnecessaryColumnsRemover()),
        ("features", FeatureEngineering()),
        ("model", HeadsLGBM()),
    ])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed, group=GROUP)
    train, held = frame.loc[~test], frame.loc[test]
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    columns = [c for c in frame.columns if c not in (TARGET, "Id")]
    pipeline.fit(train[columns], train[TARGET])
    predicted = pipeline.predict(held[columns]) + 1
    heads = (held['parentesco1'] == 1).to_numpy()
    metric = f1_score(held[TARGET].to_numpy()[heads], predicted[heads], average='macro')
    return RunResult(float(metric), held.index[heads].to_numpy(), predicted[heads])
