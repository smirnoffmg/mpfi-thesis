"""CES adapter: Kaggle kernel skooch/xgboost (E70, 20.10.2026).

costa-rican-household-poverty-prediction: the poverty level of a household, scored on
heads of household. The notebook's XGBoost model re-expressed as a scikit-learn
Pipeline; the notebook is not executed. Cell numbers are those of xgboost.ipynb.

  features — the author's feature code, kept as written (cells 3–17): idhogar label
             encoded within each part (cell 9 does train and test apart, so codes of
             the two parts collide when cells 13 and 15 join them — kept), ratio and
             difference features, means and counts over the adults of a household,
             cleaning of edjefa/edjefe and gaps, one-hot groups turned into label codes
             and averages by region over train and test rows together (cells 12–15),
             adults per household, more ratios, and the dropped columns of cell 17.
             Like the author's train/test concatenation, it is fitted on every row at
             once: the training part first, the holdout after (`first_part` rows).
  model    — the soft vote of 15 XGBClassifier (multi:softmax, max_depth 35, eta 0.15,
             min_child_weight 2, gamma 2.5, subsample 0.95, colsample_bytree 0.85,
             reg_lambda 0.35, 300 trees, random_state 217+i; cells 25, 27), each fitted
             on heads of household with balanced class weights (cell 21) after holding
             out a fifth of the households, drawn from numpy's global generator seeded
             with 100 (cells 19, 26), for early stopping after 500 rounds on 1 − macro F1
             (cell 25); columns of cells 22–23 dropped.

The notebook also fits ten random forests and blends them with the XGBoost vote
(cells 32–44); the kernel is titled "XGBoost" and that vote is what is carried over,
as the pilots carried over the model a repository named as chosen.

Behaviour on today's libraries (20.10/7), the same as the E71 check gives the original:
strings are object columns, as pandas read them in 2018; the adults-per-household count
takes the first column of the groupby count (cell 16 assigns the whole frame); xgboost
takes early stopping and the metric on the estimator, and under multi:softmax hands the
metric labels, which the metric takes as they are.

Evaluation: the competition's holdout is a fifth of the households, whole (20.10/9);
macro F1 and predictions on its heads of household, as the competition scores them.
"""

import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.metrics import f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder
from sklearn.utils import class_weight

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "skooch/xgboost"
COMPETITION = "costa-rican-household-poverty-prediction"
TASK = "ordinal"
TARGET = "Target"
GROUP = "idhogar"
METRIC = "macro_f1"
MSS_COLUMNS = ("meaneduc", "SQBmeaned", "SQBdependency")  # 20.10/4, group key excluded
# The size of the household vote; the boosters inside it are built in fit, out of reach.
MODEL_PARAMS = ("n_models",)
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))

FEATS_DIV = [('children_fraction', 'r4t1', 'r4t3'), ('working_man_fraction', 'r4h2', 'r4t3'),
             ('all_man_fraction', 'r4h3', 'r4t3'), ('human_density', 'tamviv', 'rooms'),
             ('human_bed_density', 'tamviv', 'bedrooms'), ('rent_per_person', 'v2a1', 'r4t3'),
             ('rent_per_room', 'v2a1', 'rooms'), ('mobile_density', 'qmobilephone', 'r4t3'),
             ('tablet_density', 'v18q1', 'r4t3'), ('mobile_adult_density', 'qmobilephone', 'r4t2'),
             ('tablet_adult_density', 'v18q1', 'r4t2')]
FEATS_SUB = [('people_not_living', 'tamhog', 'tamviv'), ('people_weird_stat', 'tamhog', 'r4t3')]
OHE_GROUPS = ['pared', 'piso', 'techo', 'abastagua', 'sanitario', 'energcocinar', 'elimbasu',
              'epared', 'etecho', 'eviv', 'estadocivil', 'parentesco', 'instlevel', 'lugar', 'tipovivi',
              'manual_elec']
COLS_2_OHE = ['eviv_LE', 'etecho_LE', 'epared_LE', 'elimbasu_LE', 'energcocinar_LE', 'sanitario_LE',
              'manual_elec_LE', 'pared_LE']
COLS_NUMS = ['age', 'meaneduc', 'dependency', 'hogar_nin', 'hogar_adul', 'hogar_mayor', 'hogar_total',
             'bedrooms', 'overcrowding']
NEEDLESS = ['r4t3', 'tamhog', 'tamviv', 'hhsize', 'v18q', 'v14a', 'agesq', 'mobilephone', 'female']
EXTRA_DROP = ['agg18_estadocivil1_MEAN', 'agg18_estadocivil6_COUNT', 'agg18_estadocivil7_COUNT',
              'agg18_parentesco10_COUNT', 'agg18_parentesco11_COUNT', 'agg18_parentesco12_COUNT',
              'agg18_parentesco1_COUNT', 'agg18_parentesco2_COUNT', 'agg18_parentesco3_COUNT',
              'agg18_parentesco4_COUNT', 'agg18_parentesco5_COUNT', 'agg18_parentesco6_COUNT',
              'agg18_parentesco7_COUNT', 'agg18_parentesco8_COUNT', 'agg18_parentesco9_COUNT',
              'geo_elimbasu_LE_4', 'geo_energcocinar_LE_1', 'geo_energcocinar_LE_2', 'geo_epared_LE_0',
              'geo_hogar_mayor', 'geo_manual_elec_LE_2', 'geo_pared_LE_3', 'geo_pared_LE_4',
              'geo_pared_LE_5', 'geo_pared_LE_6', 'num_over_18', 'parentesco_LE', 'rez_esc']
XGB_DROP = EXTRA_DROP + ["idhogar", "parentesco1"]
XGB_PARAMS = {'max_depth': 35, 'eta': 0.15, 'silent': 1, 'objective': 'multi:softmax',
              'min_child_weight': 2, 'num_class': 4, 'gamma': 2.5, 'colsample_bylevel': 1,
              'subsample': 0.95, 'colsample_bytree': 0.85, 'reg_lambda': 0.35}


def _do_features(df: pd.DataFrame) -> pd.DataFrame:
    for f_new, f1, f2 in FEATS_DIV:
        df['fe_' + f_new] = (df[f1] / df[f2]).astype(np.float32)
    for f_new, f1, f2 in FEATS_SUB:
        df['fe_' + f_new] = (df[f1] - df[f2]).astype(np.float32)
    aggs_num = {'age': ['min', 'max', 'mean'], 'escolari': ['min', 'max', 'mean']}
    aggs_cat: dict[str, list[str]] = {'dis': ['mean']}
    for s_ in ['estadocivil', 'parentesco', 'instlevel']:
        for f_ in [f_ for f_ in df.columns if f_.startswith(s_)]:
            aggs_cat[f_] = ['mean', 'count']
    for name_, df_ in [('18', df.query('age >= 18'))]:
        df_agg = df_.groupby('idhogar').agg({**aggs_num, **aggs_cat}).astype(np.float32)
        df_agg.columns = pd.Index(['agg' + name_ + '_' + e[0] + "_" + e[1].upper() for e in df_agg.columns.tolist()])
        df = df.join(df_agg, how='left', on='idhogar')
    return df.drop(['Id'], axis=1)


def _clean(df: pd.DataFrame) -> pd.DataFrame:
    df['dependency'] = np.sqrt(df['SQBdependency'])
    df.loc[df['edjefa'] == "no", "edjefa"] = 0
    df.loc[df['edjefe'] == "no", "edjefe"] = 0
    df.loc[(df['edjefa'] == "yes") & (df['parentesco1'] == 1), "edjefa"] = df.loc[(df['edjefa'] == "yes") & (df['parentesco1'] == 1), "escolari"]
    df.loc[(df['edjefe'] == "yes") & (df['parentesco1'] == 1), "edjefe"] = df.loc[(df['edjefe'] == "yes") & (df['parentesco1'] == 1), "escolari"]
    df.loc[df['edjefa'] == "yes", "edjefa"] = 4
    df.loc[df['edjefe'] == "yes", "edjefe"] = 4
    df['edjefe'] = df['edjefe'].astype("int")
    df['edjefa'] = df['edjefa'].astype("int")
    df['edjef'] = np.max(df[['edjefa', 'edjefe']], axis=1)
    df['v2a1'] = df['v2a1'].fillna(0)
    df['v18q1'] = df['v18q1'].fillna(0)
    df['rez_esc'] = df['rez_esc'].fillna(0)
    df.loc[df.meaneduc.isnull(), "meaneduc"] = 0
    df.loc[df.SQBmeaned.isnull(), "SQBmeaned"] = 0
    # The second line tests v14a after the first set it to 0, so it never fires; kept.
    df.loc[(df.v14a == 1) & (df.sanitario1 == 1) & (df.abastaguano == 0), "v14a"] = 0
    df.loc[(df.v14a == 1) & (df.sanitario1 == 1) & (df.abastaguano == 0), "sanitario1"] = 0
    return df


def _ohe_to_le(df: pd.DataFrame) -> pd.DataFrame:
    tmp_df = df.copy(deep=True)
    for s_ in OHE_GROUPS:
        if 'manual_' not in s_:
            cols_s_ = [f_ for f_ in df.columns if f_.startswith(s_)]
        elif 'elec' in s_:
            cols_s_ = ['public', 'planpri', 'noelec', 'coopele']
        sum_ohe = tmp_df[cols_s_].sum(axis=1).unique()
        if 0 in sum_ohe:
            col_dummy = s_ + '_dummy'
            tmp_df[col_dummy] = (tmp_df[cols_s_].sum(axis=1) == 0).astype(np.int8)
            cols_s_.append(col_dummy)
        tmp_cat = tmp_df[cols_s_].idxmax(axis=1)
        tmp_df[s_ + '_LE'] = LabelEncoder().fit_transform(tmp_cat).astype(np.int16)
        if 'parentesco1' in cols_s_:
            cols_s_.remove('parentesco1')
        tmp_df.drop(cols_s_, axis=1, inplace=True)
    return tmp_df


def _geo_aggs(df_: pd.DataFrame) -> pd.DataFrame:
    tmp_df = pd.concat([df_[(['lugar_LE', 'idhogar'] + COLS_NUMS)],
                        pd.get_dummies(df_[COLS_2_OHE], columns=COLS_2_OHE)], axis=1)
    geo_agg = tmp_df.groupby(['lugar_LE', 'idhogar']).mean().groupby('lugar_LE').mean().astype(np.float32)
    geo_agg.columns = pd.Index(['geo_' + e for e in geo_agg.columns.tolist()])
    return df_.join(geo_agg, how='left', on='lugar_LE')


def _adults_and_ratios(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df['num_over_18'] = 0
    df['num_over_18'] = df[df.age >= 18].groupby('idhogar').transform("count").iloc[:, 0]
    df['num_over_18'] = df.groupby("idhogar")["num_over_18"].transform("max")
    df['num_over_18'] = df['num_over_18'].fillna(0)
    df['bedrooms_to_rooms'] = df['bedrooms'] / df['rooms']
    df['rent_to_rooms'] = df['v2a1'] / df['rooms']
    df['tamhog_to_rooms'] = df['tamhog'] / df['rooms']
    df['r4t3_to_tamhog'] = df['r4t3'] / df['tamhog']
    df['r4t3_to_rooms'] = df['r4t3'] / df['rooms']
    df['v2a1_to_r4t3'] = df['v2a1'] / df['r4t3']
    df['v2a1_to_r4t3'] = df['v2a1'] / (df['r4t3'] - df['r4t1'])
    df['hhsize_to_rooms'] = df['hhsize'] / df['rooms']
    df['rent_to_hhsize'] = df['v2a1'] / df['hhsize']
    df['rent_to_over_18'] = df['v2a1'] / df['num_over_18']
    df.loc[df.num_over_18 == 0, "rent_to_over_18"] = df[df.num_over_18 == 0].v2a1
    return df


class AuthorFeatures(BaseEstimator, TransformerMixin):
    """Cells 3–17 over every row; the parts are processed apart where the author does."""

    def __init__(self, first_part: int = 0) -> None:
        self.first_part = first_part

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorFeatures":
        return self

    def _parts(self, df: pd.DataFrame) -> list[pd.DataFrame]:
        cut = self.first_part or len(df)
        return [df.iloc[:cut], df.iloc[cut:]] if cut < len(df) else [df]

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.astype({c: object for c in X.columns if pd.api.types.is_string_dtype(X[c])})
        parts = []
        for part in self._parts(X):
            part = part.copy()
            part['idhogar'] = LabelEncoder().fit_transform(part['idhogar'])
            parts.append(_clean(_do_features(part)))
        df = _geo_aggs(_ohe_to_le(pd.concat(parts)))
        df = pd.concat([_adults_and_ratios(part) for part in self._parts(df)])
        instlevel_cols = [s for s in df.columns.tolist() if 'instlevel' in s]
        return df.drop(NEEDLESS + instlevel_cols, axis=1)


def _xgb_metric(y_true: Any, y_pred: Any) -> float:
    pred = np.asarray(y_pred)
    labels = pred.argmax(axis=1) if pred.ndim == 2 else pred.astype(int)
    return 1 - f1_score(np.asarray(y_true), labels, average='macro')


class HouseholdVote(ClassifierMixin, BaseEstimator):
    """Cells 19–27: fifteen XGBoost models, each stopping early on a fifth of the households."""

    def __init__(self, n_models: int = 15, random_state: int = 0) -> None:
        self.n_models = n_models
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y: Any) -> "HouseholdVote":
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        weights = class_weight.compute_sample_weight('balanced', y, indices=None)
        households = X['idhogar']
        features = X.drop(XGB_DROP, axis=1)
        rng = np.random.RandomState(100 + self.random_state)
        self.models_ = []
        for i in range(self.n_models):
            cv_hhs = rng.choice(households, size=int(len(households) * 0.20), replace=False)
            cv_idx = np.isin(households, cv_hhs)
            model = xgb.XGBClassifier(random_state=217 + self.random_state + i, n_estimators=300,
                                      learning_rate=0.15, n_jobs=N_JOBS, early_stopping_rounds=500,
                                      eval_metric=_xgb_metric, **XGB_PARAMS)
            model.fit(features[~cv_idx], y[~cv_idx], sample_weight=weights[~cv_idx],
                      eval_set=[(features[cv_idx], y[cv_idx])], verbose=False)
            self.models_.append(model)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        features = X.drop(XGB_DROP, axis=1)
        return np.mean([m.predict_proba(features) for m in self.models_], axis=0)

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
    return Pipeline([("features", AuthorFeatures()), ("model", HouseholdVote())])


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
    model.fit(fit_rows[heads_fit], train[TARGET].to_numpy()[heads_fit] - 1)
    predicted = model.predict(held_rows[heads_held]) + 1
    metric = f1_score(held[TARGET].to_numpy()[heads_held], predicted, average='macro')
    return RunResult(float(metric), held.index[heads_held].to_numpy(), predicted)
