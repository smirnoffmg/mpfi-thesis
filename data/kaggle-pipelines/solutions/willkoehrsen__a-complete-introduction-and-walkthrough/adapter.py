"""CES adapter: Kaggle kernel willkoehrsen/a-complete-introduction-and-walkthrough (31.10.2026).

costa-rican-household-poverty-prediction: the poverty level of a household, scored on
heads of household. The notebook's chosen model re-expressed as a scikit-learn Pipeline;
the notebook is not executed. Cell numbers are those of the .ipynb.

  features  — the author's feature code, kept as written, over the training part and the
              holdout joined (cell 20 appends test to train; the training part first, the
              holdout after): yes/no of dependency, edjefa, edjefe as 1/0 (cell 17); gaps
              of v18q1 to 0 (cell 43); rent 0 for owned houses and a missing-rent flag
              (cell 48); rez_esc 0 outside ages 7–19, a missing flag, capped at 5 (cells
              54, 56); squared columns dropped (cell 79). Household part (cells 81–118):
              the heads' household columns, tamhog/hogar_total/r4t3 and area2 dropped,
              hhsize-diff, elec and its missing flag, walls/roof/floor and their sum,
              warning, bonus, four per-capita ratios. Individual part (cells 147–161):
              male dropped, inst, escolari/age, inst/age, tech; aggregated by household
              with min/max/sum/count/std/range (cells 163, 165), and the aggregates
              correlated above 0.95 over the households of both parts dropped (cell 168);
              merged on the heads, with the head's sex as female-head (cells 170, 183).
              One row per head of household; Id and idhogar are not features (cell 194).
  imputer,  — SimpleImputer(median) and MinMaxScaler fitted on the training heads (cell 196).
  scaler
  decorr    — columns of the scaled training heads correlated above 0.95 dropped (cells 239–241).
  select    — RFECV(RandomForestClassifier(100 trees, random_state 10), step 1, cv 3,
              macro F1) on the training heads (cells 243, 245, 251–252).
  model     — `model_gbm` (cell 259) with 10 folds on the selected features (cell 280):
              LGBMClassifier dart, colsample_bytree 0.88, learning_rate 0.028,
              min_child_samples 10, num_leaves 36, reg_alpha 0.76, reg_lambda 0.43,
              subsample_for_bin 40000, subsample 0.54, class_weight balanced, multiclass,
              10000 trees, random_state 10, fitted on each of 10 StratifiedKFold(shuffle)
              training folds; the folds' class probabilities averaged by household and the
              class of the largest predicted.

Which model: the notebook compares many and names "the Gradient Boosting Machine trained
with 10 folds on the selected features" the best (markdown cell 284; its file
gmb_10fold_selected.csv, cell 281). The hyperopt search (cells 289–306) reaches no
submission: cells 307–308 call `model_gbm` without `hyp`, so the "optimized" files repeat
the defaults; the best parameters feed only the validation split (cells 319–326) and the
dimension-reduction trial (cells 329–340), which the author says hurt.

Not carried over: EDA, plots and prints (cells 6–15, 18, 22, 36–41, 46, 50–52, 58–66,
75–77, 84–87, 94, 97, 108, 112–113, 120–143, 149, 153, 156, 171–181, 184–190, 247, 249);
the label fix of cells 25–33 (it edits `train` after `data` was built from it, and the
labels are read from the heads, so it reaches nothing); the random forest's
cross-validation, importances and submission (cells 198–208, 236); the model comparison
(cells 210–227, 253–254); the 5-fold and all-feature GBM runs (cells 261–278); hyperopt,
validation split, dimension reduction and tree drawings (cells 289–353). The eval sets and
the macro-F1 eval metric of `model_gbm` are left out: LightGBM 4 does no early stopping in
dart, so they only print.

Behaviour on today's libraries (20.10/7), the same as the E71 check gives the original:
LightGBM 4.7 ignores early stopping in dart mode, so every fold grows all 10000 trees (the
author's LightGBM of 2018 stopped after 100 rounds without gain); Imputer is SimpleImputer;
the household aggregation leaves out the columns on which one of its functions fails (Id:
std of strings; rez_esc-missing: range of booleans), as pandas 0.23 dropped them silently.
The author's fold split is unseeded; here the model seed draws it.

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
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import RFECV
from sklearn.impute import SimpleImputer
from sklearn.metrics import f1_score, make_scorer
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "willkoehrsen/a-complete-introduction-and-walkthrough"
COMPETITION = "costa-rican-household-poverty-prediction"
TASK = "ordinal"
TARGET = "Target"
GROUP = "idhogar"
METRIC = "macro_f1"
MSS_COLUMNS = ("meaneduc", "SQBmeaned", "SQBdependency")  # 20.10/4, group key excluded
# The LightGBM settings live inside the fold vote; mpfi moves them by name (PPS).
MODEL_PARAMS = ("num_leaves", "min_child_samples")
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))

IND_BOOL = ['v18q', 'dis', 'male', 'female', 'estadocivil1', 'estadocivil2', 'estadocivil3',
            'estadocivil4', 'estadocivil5', 'estadocivil6', 'estadocivil7',
            'parentesco1', 'parentesco2', 'parentesco3', 'parentesco4', 'parentesco5',
            'parentesco6', 'parentesco7', 'parentesco8', 'parentesco9', 'parentesco10',
            'parentesco11', 'parentesco12', 'instlevel1', 'instlevel2', 'instlevel3',
            'instlevel4', 'instlevel5', 'instlevel6', 'instlevel7', 'instlevel8',
            'instlevel9', 'mobilephone', 'rez_esc-missing']
IND_ORDERED = ['rez_esc', 'escolari', 'age']
HH_BOOL = ['hacdor', 'hacapo', 'v14a', 'refrig', 'paredblolad', 'paredzocalo',
           'paredpreb', 'pisocemento', 'pareddes', 'paredmad',
           'paredzinc', 'paredfibras', 'paredother', 'pisomoscer', 'pisoother',
           'pisonatur', 'pisonotiene', 'pisomadera',
           'techozinc', 'techoentrepiso', 'techocane', 'techootro', 'cielorazo',
           'abastaguadentro', 'abastaguafuera', 'abastaguano',
           'public', 'planpri', 'noelec', 'coopele', 'sanitario1',
           'sanitario2', 'sanitario3', 'sanitario5', 'sanitario6',
           'energcocinar1', 'energcocinar2', 'energcocinar3', 'energcocinar4',
           'elimbasu1', 'elimbasu2', 'elimbasu3', 'elimbasu4',
           'elimbasu5', 'elimbasu6', 'epared1', 'epared2', 'epared3',
           'etecho1', 'etecho2', 'etecho3', 'eviv1', 'eviv2', 'eviv3',
           'tipovivi1', 'tipovivi2', 'tipovivi3', 'tipovivi4', 'tipovivi5',
           'computer', 'television', 'lugar1', 'lugar2', 'lugar3',
           'lugar4', 'lugar5', 'lugar6', 'area1', 'area2', 'v2a1-missing']
HH_ORDERED = ['rooms', 'r4h1', 'r4h2', 'r4h3', 'r4m1', 'r4m2', 'r4m3', 'r4t1', 'r4t2',
              'r4t3', 'v18q1', 'tamhog', 'tamviv', 'hhsize', 'hogar_nin',
              'hogar_adul', 'hogar_mayor', 'hogar_total', 'bedrooms', 'qmobilephone']
HH_CONT = ['v2a1', 'dependency', 'edjefe', 'edjefa', 'meaneduc', 'overcrowding']
SQR = ['SQBescolari', 'SQBage', 'SQBhogar_total', 'SQBedjefe',
       'SQBhogar_nin', 'SQBovercrowding', 'SQBdependency', 'SQBmeaned', 'agesq']
ID = ['Id', 'idhogar']
GBM_PARAMS = {'boosting_type': 'dart', 'colsample_bytree': 0.88, 'learning_rate': 0.028,
              'subsample_for_bin': 40000, 'subsample': 0.54, 'reg_alpha': 0.76,
              'reg_lambda': 0.43, 'class_weight': 'balanced'}


def _range(x: pd.Series) -> Any:
    return x.max() - x.min()


_range.__name__ = 'range_'


def _household_agg(ind: pd.DataFrame) -> pd.DataFrame:
    """Cell 163's groupby-agg; a column on which a function fails is left out, as pandas 0.23 did."""
    funcs: list[Any] = ['min', 'max', 'sum', 'count', 'std', _range]
    grouped = ind.groupby('idhogar')
    results, keys = [], []
    for col in ind.columns.drop('idhogar'):
        try:
            results.append(grouped[col].agg(funcs))
        except TypeError:
            continue
        keys.append(col)
    return pd.concat(results, keys=keys, axis=1)


def _upper_correlated(frame: pd.DataFrame) -> list[Any]:
    corr_matrix = frame.corr()
    upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
    return [column for column in upper.columns if any(abs(upper[column]) > 0.95)]


def _clean(data: pd.DataFrame) -> pd.DataFrame:
    mapping = {"yes": 1, "no": 0}
    for col in ['dependency', 'edjefa', 'edjefe']:
        data[col] = data[col].replace(mapping).astype(np.float64)
    data['v18q1'] = data['v18q1'].fillna(0)
    data.loc[(data['tipovivi1'] == 1), 'v2a1'] = 0
    data['v2a1-missing'] = data['v2a1'].isnull()
    data.loc[((data['age'] > 19) | (data['age'] < 7)) & (data['rez_esc'].isnull()), 'rez_esc'] = 0
    data['rez_esc-missing'] = data['rez_esc'].isnull()
    data.loc[data['rez_esc'] > 5, 'rez_esc'] = 5
    return data.drop(columns=SQR)


def _heads(data: pd.DataFrame) -> pd.DataFrame:
    heads = data.loc[data['parentesco1'] == 1, :]
    heads = heads[ID + HH_BOOL + HH_CONT + HH_ORDERED]
    heads = heads.drop(columns=['tamhog', 'hogar_total', 'r4t3'])
    heads['hhsize-diff'] = heads['tamviv'] - heads['hhsize']
    elec: list[float] = []
    for _, row in heads.iterrows():
        if row['noelec'] == 1:
            elec.append(0)
        elif row['coopele'] == 1:
            elec.append(1)
        elif row['public'] == 1:
            elec.append(2)
        elif row['planpri'] == 1:
            elec.append(3)
        else:
            elec.append(np.nan)
    heads['elec'] = elec
    heads['elec-missing'] = heads['elec'].isnull()
    heads = heads.drop(columns='area2')
    heads['walls'] = np.argmax(np.array(heads[['epared1', 'epared2', 'epared3']]), axis=1)
    heads['roof'] = np.argmax(np.array(heads[['etecho1', 'etecho2', 'etecho3']]), axis=1)
    heads = heads.drop(columns=['etecho1', 'etecho2', 'etecho3'])
    heads['floor'] = np.argmax(np.array(heads[['eviv1', 'eviv2', 'eviv3']]), axis=1)
    heads['walls+roof+floor'] = heads['walls'] + heads['roof'] + heads['floor']
    heads['warning'] = 1 * (heads['sanitario1'] + (heads['elec'] == 0) + heads['pisonotiene']
                            + heads['abastaguano'] + (heads['cielorazo'] == 0))
    heads['bonus'] = 1 * (heads['refrig'] + heads['computer'] + (heads['v18q1'] > 0)
                          + heads['television'])
    heads['phones-per-capita'] = heads['qmobilephone'] / heads['tamviv']
    heads['tablets-per-capita'] = heads['v18q1'] / heads['tamviv']
    heads['rooms-per-capita'] = heads['rooms'] / heads['tamviv']
    heads['rent-per-capita'] = heads['v2a1'] / heads['tamviv']
    return heads


def _individuals(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    ind = data[ID + IND_BOOL + IND_ORDERED]
    ind = ind.drop(columns='male')
    ind['inst'] = np.argmax(np.array(ind[[c for c in ind if c.startswith('instl')]]), axis=1)
    ind['escolari/age'] = ind['escolari'] / ind['age']
    ind['inst/age'] = ind['inst'] / ind['age']
    ind['tech'] = ind['v18q'] + ind['mobilephone']
    ind_agg = _household_agg(ind)
    new_col = []
    for c in ind_agg.columns.levels[0]:
        for stat in ind_agg.columns.levels[1]:
            new_col.append(f'{c}-{stat}')
    ind_agg.columns = new_col
    return ind, ind_agg.drop(columns=_upper_correlated(ind_agg))


class AuthorFeatures(BaseEstimator, TransformerMixin):
    """Cells 17–194 over every row at once; one row per head of household, indexed by Id."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorFeatures":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        data = _clean(X.reset_index(drop=True).copy())
        heads = _heads(data)
        ind, ind_agg = _individuals(data)
        final = heads.merge(ind_agg, on='idhogar', how='left')
        head_gender = ind.loc[ind['parentesco1'] == 1, ['idhogar', 'female']]
        final = final.merge(head_gender, on='idhogar', how='left').rename(columns={'female': 'female-head'})
        return final.set_index('Id').drop(columns=['idhogar'])


class DropCorrelated(BaseEstimator, TransformerMixin):
    """Cells 239–241: columns correlated above 0.95 on the scaled training heads."""

    def fit(self, X: Any, y: Any = None) -> "DropCorrelated":
        frame = pd.DataFrame(X)
        to_drop = _upper_correlated(frame)
        self.keep_ = [c for c in frame.columns if c not in to_drop]
        return self

    def transform(self, X: Any) -> np.ndarray:
        return pd.DataFrame(X)[self.keep_].to_numpy()


class FoldVote(ClassifierMixin, BaseEstimator):
    """Cells 259, 280: one LightGBM per training fold, probabilities averaged over folds."""

    def __init__(self, n_folds: int = 10, n_estimators: int = 10000, num_leaves: int = 36,
                 min_child_samples: int = 10, random_state: int = 10) -> None:
        self.n_folds = n_folds
        self.n_estimators = n_estimators
        self.num_leaves = num_leaves
        self.min_child_samples = min_child_samples
        self.random_state = random_state

    def fit(self, X: Any, y: Any) -> "FoldVote":
        features, labels = np.array(X), np.array(y).reshape((-1))
        self.classes_ = np.unique(labels)
        folds = StratifiedKFold(n_splits=self.n_folds, shuffle=True, random_state=self.random_state)
        self.models_ = []
        for train_indices, _ in folds.split(features, labels):
            model = lgb.LGBMClassifier(**GBM_PARAMS, num_leaves=self.num_leaves,
                                       min_child_samples=self.min_child_samples,
                                       objective='multiclass', n_jobs=N_JOBS,
                                       n_estimators=self.n_estimators,
                                       random_state=self.random_state, verbose=-1)
            model.fit(features[train_indices], labels[train_indices])
            self.models_.append(model)
        return self

    def predict_proba(self, X: Any) -> np.ndarray:
        features = np.array(X)
        rows = np.arange(len(features))
        folds = pd.concat([pd.DataFrame(m.predict_proba(features), columns=self.classes_).assign(row=rows)
                           for m in self.models_])
        return folds.groupby('row').mean()[list(self.classes_)].to_numpy()

    def predict(self, X: Any) -> np.ndarray:
        proba = pd.DataFrame(self.predict_proba(X), columns=self.classes_)
        return proba.idxmax(axis=1).to_numpy()


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    scorer = make_scorer(f1_score, greater_is_better=True, average='macro')
    forest = RandomForestClassifier(random_state=10, n_estimators=100, n_jobs=N_JOBS)
    return Pipeline([
        ("features", AuthorFeatures()),
        ("imputer", SimpleImputer(strategy='median')),
        ("scaler", MinMaxScaler()),
        ("decorr", DropCorrelated()),
        ("select", RFECV(forest, step=1, cv=3, scoring=scorer, n_jobs=N_JOBS)),
        ("model", FoldVote()),
    ])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed, group=GROUP)
    train, held = frame.loc[~test], frame.loc[test]
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    rows = pd.concat([train, held])
    by_id = rows.reset_index().set_index('Id')
    features = pipeline[:1].fit_transform(rows.drop(columns=[TARGET]))
    fit_heads = features.index.isin(train['Id'])
    held_ids = features.index[~fit_heads]
    rest = pipeline[1:]
    rest.fit(features[fit_heads], by_id.loc[features.index[fit_heads], TARGET].astype(np.uint8).to_numpy())
    predicted = rest.predict(features[~fit_heads])
    metric = f1_score(by_id.loc[held_ids, TARGET].to_numpy(), predicted, average='macro')
    return RunResult(float(metric), by_id.loc[held_ids, 'index'].to_numpy(), predicted)
