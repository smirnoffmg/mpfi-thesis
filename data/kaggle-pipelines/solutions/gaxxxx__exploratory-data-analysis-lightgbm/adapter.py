"""CES adapter: Kaggle kernel gaxxxx/exploratory-data-analysis-lightgbm (E70, 05.11.2026).

costa-rican-household-poverty-prediction: the poverty level of a household, scored on
heads of household. The notebook's LightGBM model re-expressed as a scikit-learn
Pipeline; the notebook is not executed. Cell numbers are those of
exploratory-data-analysis-lightgbm.ipynb.

  features — the author's feature code, kept as written, on each part apart as the author
             does train and test apart (cells 5–22): rez_esc 99 → 5 on the test part only
             (cell 5, the host's forum answer; here only in `transform`, i.e. on the
             holdout); v18q1 set to v18q where v18q is 0, v2a1 gaps filled with tipovivi3
             (cell 10); edjefe/edjefa yes/no → 1/0 as floats (cell 12); roof_waste_material,
             electricity_other and head<18 flags (cells 14–15, row-wise apply written as the
             same comparisons on columns); ratio and count features (cell 17); dependency
             inf → 0 (cell 18); household means of 31 columns and mean/std/min/max/sum of
             escolari, age, escolari_age over idhogar within the part (cell 19), merged back on
             idhogar, every gap → 0 (cell 20); the columns of cell 22 dropped. Households
             are held out whole (20.10/9), so a household aggregate never crosses the parts.
  heads    — the model is trained on heads of household only (cell 21, run()).
  model    — LGBMClassifier (multiclass, lr 0.1, 14 leaves, min_child_samples 95,
             colsample_bytree 0.93, subsample 0.96 without bagging_freq, so no bags, balanced
             class weights, up to 5000 trees, n_jobs 4; cell 24, hyperparameters copied by the
             author from mlisovyi/lighgbm-hyperoptimisation-with-f1-macro) fitted on each of
             five StratifiedKFold folds (shuffle, cell 25) with early stopping after 400
             rounds on the fold's validation part; each fold's model predicts labels, the
             five labels are averaged, rounded and cast to int (cell 27).

Seeds (01.11 a, Seeds rule): the fold shuffle is unseeded in the notebook and takes the
model seed here; LightGBM runs on its default seeds there (random_state=None), here
the library default seed is replaced by the run seed.

Behaviour on today's libraries (20.10/7), the same as the E71 check gives the original:
LightGBM 4 takes early stopping as a callback; with metric='None' it refuses early
stopping, so the metric LightGBM 2.1.2's LGBMClassifier.fit set by default
(eval_metric="logloss" → multi_logloss, read from its sklearn.py) is passed explicitly.
Prediction uses the best iteration, as in both versions.

Not transferred: EDA prints (cells 3, 7, 9), the correlation print of cell 22, the
feature-importance plot (cell 26), the submission file.

Evaluation: the competition's holdout is a fifth of the households, whole (20.10/9);
macro F1 and predictions on its heads of household, as the competition scores them.
"""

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

NAME = "gaxxxx/exploratory-data-analysis-lightgbm"
COMPETITION = "costa-rican-household-poverty-prediction"
TASK = "ordinal"
TARGET = "Target"
GROUP = "idhogar"
METRIC = "macro_f1"
MSS_COLUMNS = ("meaneduc", "SQBmeaned", "SQBdependency")  # 20.10/4, group key excluded
# The LightGBM settings live inside the fold wrapper; mpfi moves them by name (PPS).
MODEL_PARAMS = ("num_leaves", "min_child_samples")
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


def _ratios(df: pd.DataFrame) -> None:
    """Cells 17–18, in the author's order of assignment."""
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


def author_features(part: pd.DataFrame, test: bool) -> pd.DataFrame:
    """Cells 5–22 on one part; the frame index is carried through the merge by Id."""
    df = part.copy()
    position = pd.Series(df.index, index=df['Id'])
    if test:
        df.loc[df['rez_esc'] == 99.0, 'rez_esc'] = 5
    df['v18q1'] = df['v18q'].where(df['v18q'] == 0, df['v18q1'])
    df['v2a1'] = df['v2a1'].fillna(value=df['tipovivi3'])
    cols = ['edjefe', 'edjefa']
    df[cols] = df[cols].replace({'no': 0, 'yes': 1}).astype(float)
    df['roof_waste_material'] = ((df['techozinc'] == 0) & (df['techoentrepiso'] == 0)
                                 & (df['techocane'] == 0) & (df['techootro'] == 0)).astype(int)
    df['electricity_other'] = ((df['public'] == 0) & (df['planpri'] == 0)
                               & (df['noelec'] == 0) & (df['coopele'] == 0)).astype(int)
    df['head<18'] = (~(df['age'] <= 18)).astype(int)
    _ratios(df)
    agg = pd.DataFrame()
    for item in AGGR_MEAN_LIST:
        agg[item + '_aggr_mean'] = df[item].groupby(df['idhogar']).mean()
    for item in OTHER_LIST:
        for function in ['mean', 'std', 'min', 'max', 'sum']:
            agg[item + '_' + function] = df[item].groupby(df['idhogar']).agg(function)
    merged = pd.merge(df, agg.reset_index(), on='idhogar')
    merged.fillna(value=0, inplace=True)
    merged.index = pd.Index(position.loc[merged['Id']].to_numpy())
    return merged.drop(columns=DROP)


class AuthorFeatures(BaseEstimator, TransformerMixin):
    """Cells 5–22; the test-only fix of cell 5 applies in `transform`, not in `fit_transform`."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorFeatures":
        return self

    def __sklearn_is_fitted__(self) -> bool:
        return True

    def fit_transform(self, X: pd.DataFrame, y: Any = None, **fit_params: Any) -> pd.DataFrame:
        return author_features(X, test=False)

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return author_features(X, test=True)


class FoldLightGBM(ClassifierMixin, BaseEstimator):
    """Cells 24–25, 27: one LightGBM per stratified fold, the rounded mean of their labels."""

    def __init__(self, n_splits: int = 5, stopping_rounds: int = 400, num_leaves: int = 14,
                 min_child_samples: int = 95, random_state: int = 0) -> None:
        self.n_splits = n_splits
        self.stopping_rounds = stopping_rounds
        self.num_leaves = num_leaves
        self.min_child_samples = min_child_samples
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y: Any) -> "FoldLightGBM":
        y = pd.Series(np.asarray(y), index=X.index)
        self.classes_ = np.unique(y)
        kf = StratifiedKFold(n_splits=self.n_splits, shuffle=True, random_state=self.random_state)
        self.models_ = []
        for train_index, test_index in kf.split(X, y):
            X_train, X_val = X.iloc[train_index], X.iloc[test_index]
            y_train, y_val = y.iloc[train_index], y.iloc[test_index]
            clf = lgb.LGBMClassifier(max_depth=-1, learning_rate=0.1, objective='multiclass',
                                     random_state=self.random_state, metric='None',
                                     n_jobs=N_JOBS, n_estimators=5000, class_weight='balanced',
                                     colsample_bytree=0.93, min_child_samples=self.min_child_samples,
                                     num_leaves=self.num_leaves, subsample=0.96, verbose=-1)
            clf.fit(X_train, y_train, eval_set=[(X_val, y_val)], eval_metric='multi_logloss',
                    callbacks=[lgb.early_stopping(self.stopping_rounds, verbose=False)])
            self.models_.append(clf)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        predicts_result = [m.predict(X) for m in self.models_]
        return np.array(predicts_result).mean(axis=0).round().astype(int)


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    return Pipeline([("features", AuthorFeatures()), ("model", FoldLightGBM())])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed, group=GROUP)
    train, held = frame.loc[~test], frame.loc[test]
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    prepare, model = pipeline[:-1], pipeline.steps[-1][1]
    fit_rows = prepare.fit_transform(train.drop(columns=[TARGET]))
    held_rows = prepare.transform(held.drop(columns=[TARGET]))
    heads = fit_rows[fit_rows['parentesco1'] == 1]
    model.fit(heads, train.loc[heads.index, TARGET].to_numpy())
    held_heads = held_rows[held_rows['parentesco1'] == 1]
    predicted = model.predict(held_heads)
    metric = f1_score(held.loc[held_heads.index, TARGET].to_numpy(), predicted, average='macro')
    return RunResult(float(metric), held_heads.index.to_numpy(), predicted)
