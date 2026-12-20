"""CES adapter: Kaggle kernel jaybob20/somesome (E70, 04.11.2026).

costa-rican-household-poverty-prediction: the poverty level of a household, scored on
heads of household. The notebook's LightGBM fold vote re-expressed as a scikit-learn
Pipeline; the notebook is not executed. Cell numbers are those of somesome.ipynb.

  features — the author's feature code, kept as written and applied to each part apart,
             as the author does with train_set and test_set: rez_esc 99 set to 5 in the
             test part only (cell 5; no row of the competition's training table has 99),
             v18q1 set to v18q where v18q is 0 and v2a1 filled with tipovivi3 (cell 10),
             edjefe/edjefa no/yes as 0/1 (cell 12), the missing roof and electricity
             categories and "head<18" (cells 14–15), the ratio features (cells 17–18),
             per-household mean of 31 member columns and mean/std/min/max/sum of
             escolari, age and escolari_age (cell 19), joined back on idhogar with every
             gap set to 0 (cell 20), and the 13 columns of cell 22 dropped. Every step
             works on one row or one household, and households are never split between
             the parts (20.10/9).
  model    — cells 21, 25, 26, 28: on heads of household only (parentesco1 == 1), a
             5-fold StratifiedKFold (shuffle, random_state 2018 — the author's) of
             LGBMClassifier (multiclass, max_depth 9, learning_rate 0.01, 2500 trees,
             num_leaves 21, colsample_bytree 0.93, subsample 0.96, min_child_samples 20,
             class_weight balanced, metric 'None' — see below), each fold fitted on
             four folds with the fifth as eval_set; every fold predicts labels for the test part, and the
             submission is the most frequent label per row (np.bincount, ties to the
             lower label).

Seeds: the author leaves LGBMClassifier at random_state=None, LightGBM's default seeds
(feature_fraction_seed 2 and the rest); the library default seed is replaced by the run
seed. The fold seed 2018 stays fixed.

Behaviour on today's libraries (20.10/7), the same as the E71 check gives the original:
strings are object columns, as pandas read them in 2018; early_stopping_rounds=50 and
verbose=100 of fit become LightGBM 4 callbacks; silent=True is no longer a parameter of
LightGBM 4 and is dropped (it only silenced the log). The author sets metric 'None' and
passes no eval_metric; LightGBM 2.1's LGBMClassifier.fit had eval_metric='logloss' by
default, turned it into 'multi_logloss' for more than two classes and wrote it over
params['metric'] (sklearn.py of 2.1.0–2.1.2, read in the sources, not run; the kernel's
LightGBM version is not recorded), so the folds stopped early on the eval
fold's multi_logloss. LightGBM 4 has no default eval_metric and keeps 'None', and early
stopping refuses to start without a metric; metric='multi_logloss' restores 2.1's
behaviour, here and in the original.

Not carried over: EDA prints, the missing-value tables (cells 3, 7, 9), the correlation
print (cell 22), the commented FactorAnalysis (cell 24), the importance plot (cell 27)
and the submission file (cell 28).

Evaluation: the competition's holdout is a fifth of the households, whole (20.10/9);
macro F1 and predictions on its heads of household, as the competition scores them.
"""

import copy
import os
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "jaybob20/somesome"
COMPETITION = "costa-rican-household-poverty-prediction"
TASK = "ordinal"
TARGET = "Target"
GROUP = "idhogar"
METRIC = "macro_f1"
MSS_COLUMNS = ("meaneduc", "SQBmeaned", "SQBdependency")  # 20.10/4, group key excluded
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))

AGGR_MEAN_LIST = ['rez_esc', 'dis', 'male', 'female', 'estadocivil1', 'estadocivil2', 'estadocivil3',
                  'estadocivil4', 'estadocivil5', 'estadocivil6', 'estadocivil7', 'parentesco2',
                  'parentesco3', 'parentesco4', 'parentesco5', 'parentesco6', 'parentesco7', 'parentesco8',
                  'parentesco9', 'parentesco10', 'parentesco11', 'parentesco12',
                  'instlevel1', 'instlevel2', 'instlevel3', 'instlevel4', 'instlevel5', 'instlevel6',
                  'instlevel7', 'instlevel8', 'instlevel9']
OTHER_LIST = ['escolari', 'age', 'escolari_age']
DROPPED = ['idhogar', 'Id', 'tamhog', 'agesq', 'hogar_adul', 'SQBescolari', 'SQBage', 'SQBhogar_total',
           'SQBedjefe', 'SQBhogar_nin', 'SQBovercrowding', 'SQBdependency', 'SQBmeaned']


def _repalce_v18q1(x: pd.Series) -> Any:
    if x['v18q'] == 0:
        return x['v18q']
    return x['v18q1']


def _fill_roof_exception(x: pd.Series) -> int:
    if (x['techozinc'] == 0) and (x['techoentrepiso'] == 0) and (x['techocane'] == 0) and (x['techootro'] == 0):
        return 1
    return 0


def _fill_no_electricity(x: pd.Series) -> int:
    if (x['public'] == 0) and (x['planpri'] == 0) and (x['noelec'] == 0) and (x['coopele'] == 0):
        return 1
    return 0


def _owner_is_adult(x: pd.Series) -> int:
    if x['age'] <= 19:
        return 0
    return 1


def _ratios(s: pd.DataFrame) -> None:
    s['adult'] = s['hogar_adul'] - s['hogar_mayor']
    s['dependency_count'] = s['hogar_nin'] + s['hogar_mayor']
    s['dependency'] = s['dependency_count'] / s['adult']
    s['child_percent'] = s['hogar_nin'] / s['hogar_total']
    s['elder_percent'] = s['hogar_mayor'] / s['hogar_total']
    s['adult_percent'] = s['hogar_adul'] / s['hogar_total']
    s['rent_per_adult'] = s['v2a1'] / s['hogar_adul']
    s['rent_per_person'] = s['v2a1'] / s['hhsize']
    s['overcrowding_room_and_bedroom'] = (s['hacdor'] + s['hacapo']) / 2
    s['no_appliances'] = s['refrig'] + s['computer'] + s['television']
    s['r4h1_percent_in_male'] = s['r4h1'] / s['r4h3']
    s['r4m1_percent_in_female'] = s['r4m1'] / s['r4m3']
    s['r4h1_percent_in_total'] = s['r4h1'] / s['hhsize']
    s['r4m1_percent_in_total'] = s['r4m1'] / s['hhsize']
    s['r4t1_percent_in_total'] = s['r4t1'] / s['hhsize']
    s['rent_per_room'] = s['v2a1'] / s['rooms']
    s['bedroom_per_room'] = s['bedrooms'] / s['rooms']
    s['elder_per_room'] = s['hogar_mayor'] / s['rooms']
    s['adults_per_room'] = s['adult'] / s['rooms']
    s['child_per_room'] = s['hogar_nin'] / s['rooms']
    s['male_per_room'] = s['r4h3'] / s['rooms']
    s['female_per_room'] = s['r4m3'] / s['rooms']
    s['room_per_person_household'] = s['hhsize'] / s['rooms']
    s['rent_per_bedroom'] = s['v2a1'] / s['bedrooms']
    s['edler_per_bedroom'] = s['hogar_mayor'] / s['bedrooms']
    s['adults_per_bedroom'] = s['adult'] / s['bedrooms']
    s['child_per_bedroom'] = s['hogar_nin'] / s['bedrooms']
    s['male_per_bedroom'] = s['r4h3'] / s['bedrooms']
    s['female_per_bedroom'] = s['r4m3'] / s['bedrooms']
    s['bedrooms_per_person_household'] = s['hhsize'] / s['bedrooms']
    s['tablet_per_person_household'] = s['v18q1'] / s['hhsize']
    s['phone_per_person_household'] = s['qmobilephone'] / s['hhsize']
    s['age_12_19'] = s['hogar_nin'] - s['r4t1']
    s['escolari_age'] = s['escolari'] / s['age']
    s['rez_esc_escolari'] = s['rez_esc'] / s['escolari']
    s['rez_esc_r4t1'] = s['rez_esc'] / s['r4t1']
    s['rez_esc_r4t2'] = s['rez_esc'] / s['r4t2']
    s['rez_esc_r4t3'] = s['rez_esc'] / s['r4t3']
    s['rez_esc_age'] = s['rez_esc'] / s['age']


def author_features(X: pd.DataFrame, test_part: bool) -> pd.DataFrame:
    """Cells 5–22 on one part (train_set or test_set)."""
    s = X.astype({c: object for c in X.columns if pd.api.types.is_string_dtype(X[c])})
    if test_part:
        s.loc[s['rez_esc'] == 99.0, 'rez_esc'] = 5
    s['v18q1'] = s.apply(lambda x: _repalce_v18q1(x), axis=1)
    s['v2a1'] = s['v2a1'].fillna(value=s['tipovivi3'])
    cols = ['edjefe', 'edjefa']
    s[cols] = s[cols].replace({'no': 0, 'yes': 1}).astype(float)
    s['roof_waste_material'] = np.nan
    s['electricity_other'] = np.nan
    s['roof_waste_material'] = s.apply(lambda x: _fill_roof_exception(x), axis=1)
    s['electricity_other'] = s.apply(lambda x: _fill_no_electricity(x), axis=1)
    s['head<18'] = s.apply(lambda x: _owner_is_adult(x), axis=1)
    _ratios(s)
    s['dependency'] = s['dependency'].replace({np.inf: 0})
    agg = pd.DataFrame()
    for item in AGGR_MEAN_LIST:
        agg[item + '_aggr_mean'] = s[item].groupby(s['idhogar']).mean()
    for item in OTHER_LIST:
        for function in ['mean', 'std', 'min', 'max', 'sum']:
            agg[item + '_' + function] = s[item].groupby(s['idhogar']).agg(function)
    merged = pd.merge(s, agg.reset_index(), on='idhogar')
    merged.index = s.index
    merged.fillna(value=0, inplace=True)
    return merged.drop(columns=DROPPED)


class AuthorFeatures(BaseEstimator, TransformerMixin):
    """Cells 5–22; the rez_esc fix of cell 5 touches only the test part, as the author's."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorFeatures":
        return self

    def fit_transform(self, X: pd.DataFrame, y: Any = None, **fit_params: Any) -> pd.DataFrame:
        return author_features(X, test_part=False)

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return author_features(X, test_part=True)


class FoldVote(ClassifierMixin, BaseEstimator):
    """Cells 21, 25, 26, 28: heads of household, five early-stopped folds, majority vote."""

    def __init__(self, n_estimators: int = 2500, max_depth: int = 9, num_leaves: int = 21,
                 learning_rate: float = 0.01, fold_seed: int = 2018, random_state: int = 0) -> None:
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.num_leaves = num_leaves
        self.learning_rate = learning_rate
        self.fold_seed = fold_seed
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y: Any) -> "FoldVote":
        heads = (X['parentesco1'] == 1).to_numpy()
        train = X[heads]
        y = pd.Series(np.asarray(y)[heads], index=train.index)
        self.classes_ = np.unique(y)
        clf = lgb.LGBMClassifier(max_depth=self.max_depth, learning_rate=self.learning_rate,
                                 objective='multiclass', random_state=self.random_state,
                                 metric='multi_logloss', n_jobs=N_JOBS, n_estimators=self.n_estimators,
                                 class_weight='balanced', colsample_bytree=0.93, min_child_samples=20,
                                 num_leaves=self.num_leaves, subsample=0.96)
        kf = StratifiedKFold(n_splits=5, shuffle=True, random_state=self.fold_seed)
        self.models_ = []
        for train_index, test_index in kf.split(train, y):
            X_train, X_val = train.iloc[train_index], train.iloc[test_index]
            y_train, y_val = y.iloc[train_index], y.iloc[test_index]
            clf.fit(X_train, y_train, eval_set=[(X_val, y_val)],
                    callbacks=[lgb.early_stopping(50), lgb.log_evaluation(100)])
            self.models_.append(copy.deepcopy(clf))
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        votes = [m.predict(X) for m in self.models_]
        return np.array([np.argmax(np.bincount(x)) for x in np.vstack(votes).T])


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    return Pipeline([("features", AuthorFeatures()), ("model", FoldVote())])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed, group=GROUP)
    train, held = frame.loc[~test], frame.loc[test]
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    pipeline.fit(train.drop(columns=[TARGET]), train[TARGET])
    predicted = pipeline.predict(held.drop(columns=[TARGET]))
    heads = (held['parentesco1'] == 1).to_numpy()
    metric = f1_score(held[TARGET].to_numpy()[heads], predicted[heads], average='macro')
    return RunResult(float(metric), held.index[heads].to_numpy(), predicted[heads])
