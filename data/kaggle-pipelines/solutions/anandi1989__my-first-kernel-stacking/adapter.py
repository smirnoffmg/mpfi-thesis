"""CES adapter: Kaggle kernel anandi1989/my-first-kernel-stacking (E70, 06.11.2026).

costa-rican-household-poverty-prediction: the poverty level of a household, scored on
heads of household. The notebook's three-level stack re-expressed as a scikit-learn
Pipeline; the notebook is not executed. Cell numbers are those of
my-first-kernel-stacking.ipynb.

  features — the author's feature code, kept as written and run on each part apart, as
             the author runs it on train and test apart (cells 5–21): the rez_esc 99 → 5
             fix on the test part only (cell 5), v18q1 set to 0 where v18q is 0 and v2a1
             gaps filled from tipovivi3 (cell 10), edjefe/edjefa yes/no → 1/0 (cell 12),
             the two missing one-hot columns roof_waste_material and electricity_other
             (cell 14), ratio and difference features (cell 16), dependency inf → 0
             (cell 17), household means of 31 columns and mean/std/min/max/sum of
             escolari, age and escolari_age by idhogar within the part (cell 18), the
             merge and fillna(0) (cell 19), the dropped columns of cell 21.
  model    — Ensemble(mode=2) of cells 22 and 27: three LGBMClassifier base models
             (cell 23 parameters, seed 99) fitted on 3 stratified folds (shuffle,
             random_state 2016), out-of-fold labels for training and the mean of the
             three fold models' labels for the test rows; then XGBClassifier (cell 26:
             eta 0.1, 1000 trees, depth 5, subsample/colsample 0.8, seed 27) and
             ExtraTreesClassifier (100 trees, depth 6, min_samples_split 10,
             random_state 10), each fitted three times on the training labels with one
             base column left out, their predictions averaged; LogisticRegression on
             the two averaged columns gives the submitted label (cell 28).
  heads    — the model is fitted on heads of household of the training part (cell 20)
             and, as the competition scores, predicted for the heads of the holdout; the
             author predicts every test row, and a row's prediction does not depend on
             other rows' (the features of cells 18–19 do, within a household, and are
             computed on every row of the part).

Seeds: the author fixes every seed (LightGBM 99, xgboost 27, ExtraTrees 10, folds
2016); the run's model seed s is added to the three model seeds (99+s, 27+s, 10+s), so
seed 0 is the author's run; the fold seed 2016 stays fixed.

Behaviour on today's libraries (20.10/7), the same as the E71 check gives the original:
xgboost 3 accepts only labels 0..n-1 and refuses the author's 1..4, so the xgboost
stacker encodes the labels and decodes its predictions, as the author's xgboost did by
itself; with four classes it switches 'binary:logistic' to 'multi:softprob' as before.

Not transferred: the target share and missing-value tables (cells 3, 7, 9), the
correlation with the target (cell 21, printed only in a comment), the unused
MLPClassifier and RandomForestClassifier (cell 26), the submission file.

Evaluation: the competition's holdout is a fifth of the households, whole (20.10/9);
macro F1 and predictions on its heads of household, as the competition scores them.
"""

import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin, clone
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder
from xgboost.sklearn import XGBClassifier

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "anandi1989/my-first-kernel-stacking"
COMPETITION = "costa-rican-household-poverty-prediction"
TASK = "ordinal"
TARGET = "Target"
GROUP = "idhogar"
METRIC = "macro_f1"
MSS_COLUMNS = ("meaneduc", "SQBmeaned", "SQBdependency")  # 20.10/4, group key excluded
# The models of the stack are built in fit, out of reach of mpfi's own choice.
MODEL_PARAMS = ("n_splits",)
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))

AGGR_MEAN_LIST = ['rez_esc', 'dis', 'male', 'female', 'estadocivil1', 'estadocivil2', 'estadocivil3',
                  'estadocivil4', 'estadocivil5', 'estadocivil6', 'estadocivil7', 'parentesco2',
                  'parentesco3', 'parentesco4', 'parentesco5', 'parentesco6', 'parentesco7', 'parentesco8',
                  'parentesco9', 'parentesco10', 'parentesco11', 'parentesco12',
                  'instlevel1', 'instlevel2', 'instlevel3', 'instlevel4', 'instlevel5', 'instlevel6',
                  'instlevel7', 'instlevel8', 'instlevel9']
OTHER_LIST = ['escolari', 'age', 'escolari_age']
DROP = ['idhogar', 'Id', 'tamhog', 'agesq', 'hogar_adul', 'SQBescolari', 'SQBage', 'SQBhogar_total',
        'SQBedjefe', 'SQBhogar_nin', 'SQBovercrowding', 'SQBdependency', 'SQBmeaned']

LGB_PARAMS_1 = {'learning_rate': 0.01, 'n_estimators': 200, 'subsample': 0.8, 'subsample_freq': 5,
                'colsample_bytree': 0.8, 'max_bin': 10, 'min_child_samples': 44, 'seed': 99,
                'metric': 'multi_logloss', 'boosting_type': 'gbdt'}
LGB_PARAMS_2 = {'learning_rate': 0.02, 'n_estimators': 300, 'subsample': 0.7, 'subsample_freq': 2,
                'colsample_bytree': 0.3, 'num_leaves': 16, 'seed': 99}
LGB_PARAMS_3 = {'learning_rate': 0.01, 'n_estimators': 100, 'subsample': 0.7, 'subsample_freq': 3,
                'colsample_bytree': 0.85, 'num_leaves': 28, 'max_bin': 10, 'min_child_samples': 70,
                'seed': 99}
XGB_PARAMS = {'learning_rate': 0.1, 'n_estimators': 1000, 'max_depth': 5, 'min_child_weight': 1,
              'gamma': 0, 'subsample': 0.8, 'colsample_bytree': 0.8, 'objective': 'binary:logistic',
              'scale_pos_weight': 1}


def _features(df: pd.DataFrame) -> pd.DataFrame:
    """Cells 10–17 on one part."""
    df['v18q1'] = df.apply(lambda x: x['v18q'] if x['v18q'] == 0 else x['v18q1'], axis=1)
    df['v2a1'] = df['v2a1'].fillna(value=df['tipovivi3'])
    cols = ['edjefe', 'edjefa']
    df[cols] = df[cols].replace({'no': 0, 'yes': 1}).astype(float)
    df['roof_waste_material'] = np.nan
    df['electricity_other'] = np.nan
    df['roof_waste_material'] = df.apply(
        lambda x: 1 if (x['techozinc'] == 0) and (x['techoentrepiso'] == 0) and (x['techocane'] == 0)
        and (x['techootro'] == 0) else 0, axis=1)
    df['electricity_other'] = df.apply(
        lambda x: 1 if (x['public'] == 0) and (x['planpri'] == 0) and (x['noelec'] == 0)
        and (x['coopele'] == 0) else 0, axis=1)
    df['adult'] = df['hogar_adul'] - df['hogar_mayor']
    df['dependency_count'] = df['hogar_nin'] + df['hogar_mayor']
    df['dependency'] = df['dependency_count'] / df['adult']
    df['child_percent'] = df['hogar_nin'] / df['hogar_total']
    df['elder_percent'] = df['hogar_mayor'] / df['hogar_total']
    df['adult_percent'] = df['hogar_adul'] / df['hogar_total']
    df['rent_per_adult'] = df['v2a1'] / df['hogar_adul']
    df['rent_per_person'] = df['v2a1'] / df['hhsize']
    df['overcrowding_room_and_bedroom'] = (df['hacdor'] + df['hacapo']) / 2
    df['no_appliances'] = df['refrig'] + df['computer'] + df['television']
    df['r4h1_percent_in_male'] = df['r4h1'] / df['r4h3']
    df['r4m1_percent_in_female'] = df['r4m1'] / df['r4m3']
    df['r4h1_percent_in_total'] = df['r4h1'] / df['hhsize']
    df['r4m1_percent_in_total'] = df['r4m1'] / df['hhsize']
    df['r4t1_percent_in_total'] = df['r4t1'] / df['hhsize']
    df['rent_per_room'] = df['v2a1'] / df['rooms']
    df['bedroom_per_room'] = df['bedrooms'] / df['rooms']
    df['elder_per_room'] = df['hogar_mayor'] / df['rooms']
    df['adults_per_room'] = df['adult'] / df['rooms']
    df['child_per_room'] = df['hogar_nin'] / df['rooms']
    df['male_per_room'] = df['r4h3'] / df['rooms']
    df['female_per_room'] = df['r4m3'] / df['rooms']
    df['room_per_person_household'] = df['hhsize'] / df['rooms']
    df['rent_per_bedroom'] = df['v2a1'] / df['bedrooms']
    df['edler_per_bedroom'] = df['hogar_mayor'] / df['bedrooms']
    df['adults_per_bedroom'] = df['adult'] / df['bedrooms']
    df['child_per_bedroom'] = df['hogar_nin'] / df['bedrooms']
    df['male_per_bedroom'] = df['r4h3'] / df['bedrooms']
    df['female_per_bedroom'] = df['r4m3'] / df['bedrooms']
    df['bedrooms_per_person_household'] = df['hhsize'] / df['bedrooms']
    df['tablet_per_person_household'] = df['v18q1'] / df['hhsize']
    df['phone_per_person_household'] = df['qmobilephone'] / df['hhsize']
    df['age_12_19'] = df['hogar_nin'] - df['r4t1']
    df['escolari_age'] = df['escolari'] / df['age']
    df['rez_esc_escolari'] = df['rez_esc'] / df['escolari']
    df['rez_esc_r4t1'] = df['rez_esc'] / df['r4t1']
    df['rez_esc_r4t2'] = df['rez_esc'] / df['r4t2']
    df['rez_esc_r4t3'] = df['rez_esc'] / df['r4t3']
    df['rez_esc_age'] = df['rez_esc'] / df['age']
    df['dependency'] = df['dependency'].replace({np.inf: 0})
    return df


def _aggregates(df: pd.DataFrame) -> pd.DataFrame:
    """Cells 18–19 on one part: household aggregates merged back, gaps filled with 0."""
    agg = pd.DataFrame()
    for item in AGGR_MEAN_LIST:
        agg[item + '_aggr_mean'] = df[item].groupby(df['idhogar']).mean()
    for item in OTHER_LIST:
        for function in ['mean', 'std', 'min', 'max', 'sum']:
            agg[item + '_' + function] = df[item].groupby(df['idhogar']).agg(function)
    merged = pd.merge(df, agg.reset_index(), on='idhogar')
    merged.fillna(value=0, inplace=True)
    return merged


class AuthorFeatures(BaseEstimator, TransformerMixin):
    """Cells 5–21 on each part apart: the training part first, the holdout after."""

    def __init__(self, first_part: int = 0) -> None:
        self.first_part = first_part

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorFeatures":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        cut = self.first_part or len(X)
        parts = []
        for k, part in enumerate([X.iloc[:cut], X.iloc[cut:]]):
            if len(part) == 0:
                continue
            part = part.copy()
            if k == 1:
                part.loc[part['rez_esc'] == 99.0, 'rez_esc'] = 5
            out = _aggregates(_features(part))
            out.index = part.index
            parts.append(out)
        return pd.concat(parts)


class EncodedXGB(XGBClassifier):
    """xgboost 3 takes labels 0..n-1 only; the author's xgboost encoded 1..4 itself (20.10/7)."""

    def fit(self, X: Any, y: Any, **kwargs: Any) -> "EncodedXGB":
        self.encoder_ = LabelEncoder().fit(y)
        return super().fit(X, self.encoder_.transform(y), **kwargs)

    def predict(self, X: Any, **kwargs: Any) -> np.ndarray:
        return self.encoder_.inverse_transform(super().predict(X, **kwargs))


class Mode2Stack(ClassifierMixin, BaseEstimator):
    """Ensemble.fit_predict of cell 22 with mode=2 and the models of cells 25–27."""

    def __init__(self, n_splits: int = 3, random_state: int = 0) -> None:
        self.n_splits = n_splits
        self.random_state = random_state

    def _models(self) -> tuple[list[Any], list[Any], Any]:
        s = self.random_state
        base = [LGBMClassifier(**{**p, 'seed': 99 + s}, n_jobs=N_JOBS, verbose=-1)
                for p in (LGB_PARAMS_1, LGB_PARAMS_2, LGB_PARAMS_3)]
        xgb = EncodedXGB(**XGB_PARAMS, n_jobs=N_JOBS, seed=27 + s)
        et = ExtraTreesClassifier(n_estimators=100, max_depth=6, min_samples_split=10, random_state=10 + s)
        return base, [xgb, et], LogisticRegression()

    def fit(self, X: pd.DataFrame, y: Any) -> "Mode2Stack":
        X, y = np.array(X), np.array(y)
        self.classes_ = np.unique(y)
        base, stackers, final = self._models()
        folds = list(StratifiedKFold(n_splits=self.n_splits, shuffle=True, random_state=2016).split(X, y))
        S_train = np.zeros((X.shape[0], len(base)))
        self.base_ = []
        for i, clf in enumerate(base):
            fitted = []
            for train_idx, test_idx in folds:
                model = clone(clf).fit(X[train_idx], y[train_idx])
                S_train[test_idx, i] = model.predict(X[test_idx])
                fitted.append(model)
            self.base_.append(fitted)
        S_train_2 = np.zeros((S_train.shape[0], len(stackers)))
        self.stackers_ = []
        for i, clf in enumerate(stackers):
            S_train_i_2 = np.zeros((S_train.shape[0], S_train.shape[1]))
            fitted = []
            for j in range(S_train.shape[1]):
                S_tr = S_train[:, np.arange(S_train.shape[1]) != j]
                model = clone(clf).fit(S_tr, y)
                S_train_i_2[:, j] = model.predict(S_tr)
                fitted.append(model)
            S_train_2[:, i] = S_train_i_2.mean(axis=1)
            self.stackers_.append(fitted)
        self.final_ = final.fit(S_train_2, y)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        T = np.array(X)
        S_test = np.column_stack([
            np.column_stack([m.predict(T) for m in fitted]).mean(axis=1) for fitted in self.base_
        ])
        S_test_2 = np.column_stack([
            np.column_stack([m.predict(S_test[:, np.arange(S_test.shape[1]) != j])
                             for j, m in enumerate(fitted)]).mean(axis=1)
            for fitted in self.stackers_
        ])
        return self.final_.predict(S_test_2)


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    return Pipeline([("features", AuthorFeatures()), ("model", Mode2Stack())])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed, group=GROUP)
    train, held = frame.loc[~test], frame.loc[test]
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    if "features" in pipeline.named_steps:
        pipeline.set_params(features__first_part=len(train))
    prepare, model = pipeline[:-1], pipeline.steps[-1][1]
    features = prepare.fit_transform(pd.concat([train, held]).drop(columns=[TARGET]))
    fit_rows, held_rows = features.iloc[:len(train)], features.iloc[len(train):]
    heads_fit = (fit_rows['parentesco1'] == 1).to_numpy()
    heads_held = (held_rows['parentesco1'] == 1).to_numpy()
    model.fit(fit_rows[heads_fit].drop(columns=DROP), train[TARGET].to_numpy()[heads_fit])
    predicted = model.predict(held_rows[heads_held].drop(columns=DROP))
    metric = f1_score(held[TARGET].to_numpy()[heads_held], predicted, average='macro')
    return RunResult(float(metric), held.index[heads_held].to_numpy(), predicted)
