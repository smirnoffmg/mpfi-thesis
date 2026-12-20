"""CES adapter: Kaggle kernel mlisovyi/feature-engineering-lighgbm-with-f1-macro (E70, 01.11.2026).

costa-rican-household-poverty-prediction: the poverty level of a household, scored on
heads of household. The notebook's final voting classifier re-expressed as a scikit-learn
Pipeline; the notebook is not executed. Cell numbers are those of the .ipynb.

  features — the author's feature code, kept as written. Each part on its own (cell 10,
             as the author processes train.csv and test.csv apart): encode_data (cell 3:
             dependency, edjefe, edjefa yes/no → 1/0 as float32, idhogar label encoded
             within the part, so the codes of the two parts collide when cells 13–18 join
             them — kept, as in skooch/xgboost); gaps of v2a1, v18q1, meaneduc, SQBmeaned
             → 0, rez_esc → −1; do_features (cell 5: 17 ratio and 3 difference features,
             min/max/mean/count/std over the adults of a household, means of the
             estadocivil/parentesco/instlevel columns over them; SQB*, agesq, Id, hhsize,
             female, area2 dropped). Then over every row at once, the training part first
             and the holdout after (`first_part` rows), as train_test_apply_func joins
             train and test (cell 13): one-hot groups turned into label codes (cells 6, 14)
             and per-region means of household means (cell 18). No target is read.
  model    — the soft vote of the ten LightGBM models of the outer loop of cell 36
             (cells 34, 36, 38): heads of household only (cell 21), target − 1, the
             columns of cell 22 and idhogar dropped; StratifiedKFold(10, shuffle,
             random_state 314) over them; on each outer fold an LGBMClassifier
             (multiclass, max_depth −1, metric None, up to 5000 trees, class_weight
             balanced, the hard-coded optimum of cell 30: colsample_bytree 0.89,
             min_child_samples 90, num_leaves 14, subsample 0.96 — no bagging, as
             subsample_freq stays 0; random_state 314 + fold) is fitted on the other nine
             folds, with learning rate 0.1·0.99^iter floored at 0.02 (cell 28) and early
             stopping after 300 rounds without gain in macro F1 on the held fold (cell 28;
             eval_set train and early_stop, cell 34). VotingPrefitClassifier (cell 32)
             averages their probabilities with equal weights (vc_w0, cell 38) under
             voting 'soft'.

Which model: the notebook writes seven submissions (cell 57) — the first outer model alone
and vc_w0/w1/w2 under soft and hard voting. Cell 37 calls the vote "the final voting
classifier" and the introduction says the voting classifier averages several LightGBM
models; vc_w0 is the one the author's nested loop scores (cell 34), and soft voting is the
averaging the introduction names. That vote is carried over.

Seeds: the author's seed is 314 — the outer fold split and the model of fold k at 314 + k.
Here the run's model seed takes both places: folds at model_seed, models at
model_seed + k; model seed 314 is the author's run.

Not carried over, and why: the inner loop of train_model_in_nestedCV (cell 34; ten models
per outer fold, used only for the printed performance estimates — their predictions never
reach the vote, and LightGBM and StratifiedKFold take integer seeds, so skipping them
leaves the outer models unchanged); the weighted votes vc_w1, vc_w2 and the hard votes,
the single model clf_final (cells 38, 57: other submissions); info prints and the
fold table (cells 9, 11, 15, 19, 40, 42); correlations and heatmap (cells 24–25), gain and
SHAP importances (cells 49–54), the submission files (cells 56–58).

Behaviour on today's libraries (20.10/7), the same as the E71 check gives the original:
strings are object columns, as pandas read them in 2018; LightGBM 4 takes early stopping
as a callback and hands a custom metric the scores as an (n, classes) matrix, which the
author's reshape of the old flat class-major vector meant; LightGBM 4 leaves the training
set out of early stopping (LightGBM 2 checked it too), the same in the original's run here;
`silent` of LightGBM 2 is verbose −1; n_jobs is CES_N_JOBS (the author's 4).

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
from sklearn.preprocessing import LabelEncoder

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "mlisovyi/feature-engineering-lighgbm-with-f1-macro"
COMPETITION = "costa-rican-household-poverty-prediction"
TASK = "ordinal"
TARGET = "Target"
GROUP = "idhogar"
METRIC = "macro_f1"
MSS_COLUMNS = ("meaneduc", "SQBmeaned", "SQBdependency")  # 20.10/4, group key excluded
# The LightGBM settings live inside the vote; mpfi moves them by name (PPS).
MODEL_PARAMS = ("num_leaves", "min_child_samples")
SPLIT_SEED = kaggle.SPLIT_SEED
AUTHOR_SEED = 314

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))

FEATS_DIV = [('children_fraction', 'r4t1', 'r4t3'), ('working_man_fraction', 'r4h2', 'r4t3'),
             ('all_man_fraction', 'r4h3', 'r4t3'), ('human_density', 'tamviv', 'rooms'),
             ('human_bed_density', 'tamviv', 'bedrooms'), ('bed_density', 'bedrooms', 'rooms'),
             ('rent_per_person', 'v2a1', 'r4t3'), ('rent_per_room', 'v2a1', 'rooms'),
             ('mobile_density', 'qmobilephone', 'r4t3'), ('tablet_density', 'v18q1', 'r4t3'),
             ('mobile_adult_density', 'qmobilephone', 'r4t2'), ('tablet_adult_density', 'v18q1', 'r4t2'),
             ('male_over_female', 'r4h3', 'r4m3'), ('man12plus_over_women12plus', 'r4h2', 'r4m2'),
             ('pesioner_over_working', 'hogar_mayor', 'hogar_adul'),
             ('children_over_working', 'hogar_nin', 'hogar_adul'),
             ('education_fraction', 'escolari', 'age')]
FEATS_SUB = [('people_not_living', 'tamhog', 'tamviv'), ('non_bedrooms', 'rooms', 'bedrooms'),
             ('people_weird_stat', 'tamhog', 'r4t3')]
OHE_GROUPS = ['pared', 'piso', 'techo', 'abastagua', 'sanitario', 'energcocinar', 'elimbasu',
              'epared', 'etecho', 'eviv', 'estadocivil', 'parentesco', 'instlevel', 'lugar', 'tipovivi',
              'manual_elec']
COLS_2_OHE = ['eviv_LE', 'etecho_LE', 'epared_LE', 'elimbasu_LE', 'energcocinar_LE', 'sanitario_LE',
              'manual_elec_LE', 'pared_LE']
COLS_NUMS = ['age', 'meaneduc', 'dependency', 'hogar_nin', 'hogar_adul', 'hogar_mayor', 'hogar_total',
             'bedrooms', 'overcrowding']
COLS_2_DROP = ['abastagua_LE', 'agg18_estadocivil1_MEAN', 'agg18_instlevel6_MEAN', 'agg18_parentesco10_MEAN',
               'agg18_parentesco11_MEAN', 'agg18_parentesco12_MEAN', 'agg18_parentesco4_MEAN',
               'agg18_parentesco5_MEAN', 'agg18_parentesco6_MEAN', 'agg18_parentesco7_MEAN',
               'agg18_parentesco8_MEAN', 'agg18_parentesco9_MEAN', 'fe_people_not_living',
               'fe_people_weird_stat', 'geo_elimbasu_LE_3_MEAN', 'geo_elimbasu_LE_4_MEAN',
               'geo_energcocinar_LE_0_MEAN', 'geo_energcocinar_LE_1_MEAN', 'geo_energcocinar_LE_2_MEAN',
               'geo_epared_LE_0_MEAN', 'geo_epared_LE_2_MEAN', 'geo_etecho_LE_2_MEAN', 'geo_eviv_LE_0_MEAN',
               'geo_hogar_mayor_MEAN', 'geo_hogar_nin_MEAN', 'geo_manual_elec_LE_1_MEAN',
               'geo_manual_elec_LE_2_MEAN', 'geo_manual_elec_LE_3_MEAN', 'geo_pared_LE_0_MEAN',
               'geo_pared_LE_1_MEAN', 'geo_pared_LE_3_MEAN', 'geo_pared_LE_4_MEAN', 'geo_pared_LE_5_MEAN',
               'geo_pared_LE_6_MEAN', 'geo_pared_LE_7_MEAN', 'hacapo', 'hacdor', 'mobilephone',
               'parentesco1', 'parentesco_LE', 'rez_esc', 'techo_LE', 'v14a', 'v18q']
MODEL_DROP = COLS_2_DROP + ['idhogar']


def _encode_data(df: pd.DataFrame) -> None:
    yes_no_map = {'no': 0, 'yes': 1}
    df['dependency'] = df['dependency'].replace(yes_no_map).astype(np.float32)
    df['edjefe'] = df['edjefe'].replace(yes_no_map).astype(np.float32)
    df['edjefa'] = df['edjefa'].replace(yes_no_map).astype(np.float32)
    df['idhogar'] = LabelEncoder().fit_transform(df['idhogar'])


def _do_features(df: pd.DataFrame) -> pd.DataFrame:
    for f_new, f1, f2 in FEATS_DIV:
        df['fe_' + f_new] = (df[f1] / df[f2]).astype(np.float32)
    for f_new, f1, f2 in FEATS_SUB:
        df['fe_' + f_new] = (df[f1] - df[f2]).astype(np.float32)
    aggs_num = {'age': ['min', 'max', 'mean', 'count'],
                'escolari': ['min', 'max', 'mean', 'std'],
                'fe_education_fraction': ['min', 'max', 'mean', 'std']}
    aggs_cat: dict[str, list[str]] = {'dis': ['mean']}
    for s_ in ['estadocivil', 'parentesco', 'instlevel']:
        for f_ in [f_ for f_ in df.columns if f_.startswith(s_)]:
            aggs_cat[f_] = ['mean']
    for name_, df_ in [('18', df.query('age >= 18'))]:
        df_agg = df_.groupby('idhogar').agg({**aggs_num, **aggs_cat}).astype(np.float32)
        df_agg.columns = pd.Index(['agg' + name_ + '_' + e[0] + "_" + e[1].upper() for e in df_agg.columns.tolist()])
        df = df.join(df_agg, how='left', on='idhogar')
    df = df.drop([f_ for f_ in df.columns if f_.startswith('SQB') or f_ == 'agesq'], axis=1)
    df = df.drop(['Id'], axis=1)
    return df.drop(['hhsize', 'female', 'area2'], axis=1)


def _process_df(df_: pd.DataFrame) -> pd.DataFrame:
    _encode_data(df_)
    for f_ in ['v2a1', 'v18q1', 'meaneduc', 'SQBmeaned']:
        df_[f_] = df_[f_].fillna(0)
    df_['rez_esc'] = df_['rez_esc'].fillna(-1)
    return _do_features(df_)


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
    geo_agg.columns = pd.Index(['geo_' + e + '_MEAN' for e in geo_agg.columns.tolist()])
    return df_.join(geo_agg, how='left', on='lugar_LE')


class AuthorFeatures(BaseEstimator, TransformerMixin):
    """Cells 3–18 over every row; the parts are processed apart where the author does."""

    def __init__(self, first_part: int = 0) -> None:
        self.first_part = first_part

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorFeatures":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.astype({c: object for c in X.columns if pd.api.types.is_string_dtype(X[c])})
        cut = self.first_part or len(X)
        parts = [X.iloc[:cut], X.iloc[cut:]] if cut < len(X) else [X]
        df = pd.concat([_process_df(part.copy()) for part in parts])
        return _geo_aggs(_ohe_to_le(df))


def _macro_f1(truth: Any, predictions: Any) -> tuple[str, float, bool]:
    pred_labels = np.asarray(predictions).argmax(axis=1)
    return ('macroF1', float(f1_score(truth, pred_labels, average='macro')), True)


def _learning_rate(current_iter: int) -> float:
    return max(0.1 * np.power(.99, current_iter), 0.02)


class OuterFoldVote(ClassifierMixin, BaseEstimator):
    """Cells 28–38: ten LightGBM models of the outer folds, each stopping on its held fold."""

    def __init__(self, n_folds: int = 10, random_state: int = AUTHOR_SEED, num_leaves: int = 14,
                 min_child_samples: int = 90, colsample_bytree: float = 0.89,
                 subsample: float = 0.96) -> None:
        self.n_folds = n_folds
        self.random_state = random_state
        self.num_leaves = num_leaves
        self.min_child_samples = min_child_samples
        self.colsample_bytree = colsample_bytree
        self.subsample = subsample

    def fit(self, X: pd.DataFrame, y: Any) -> "OuterFoldVote":
        X = X.drop(MODEL_DROP, axis=1)
        y = pd.Series(np.asarray(y), index=X.index)
        self.classes_ = np.unique(y)
        outer_cv = StratifiedKFold(self.n_folds, shuffle=True, random_state=self.random_state)
        self.models_ = []
        for fold, (trn_idx, stp_idx) in enumerate(outer_cv.split(X, y)):
            X_out, y_out = X.iloc[trn_idx], y.iloc[trn_idx]
            X_stp, y_stp = X.iloc[stp_idx], y.iloc[stp_idx]
            model = lgb.LGBMClassifier(
                max_depth=-1, learning_rate=0.1, objective='multiclass', metric='None',
                n_jobs=N_JOBS, n_estimators=5000, class_weight='balanced', verbose=-1,
                colsample_bytree=self.colsample_bytree, min_child_samples=self.min_child_samples,
                num_leaves=self.num_leaves, subsample=self.subsample,
                random_state=self.random_state + fold,
            )
            model.fit(X_out, y_out, eval_set=[(X_out, y_out), (X_stp, y_stp)],
                      eval_names=['train', 'early_stop'], eval_metric=_macro_f1,
                      categorical_feature='auto',
                      callbacks=[lgb.reset_parameter(learning_rate=_learning_rate),
                                 lgb.early_stopping(300, verbose=False)])
            self.models_.append(model)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        features = X.drop(MODEL_DROP, axis=1)
        return np.average([m.predict_proba(features) for m in self.models_], axis=0)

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
    return Pipeline([("features", AuthorFeatures()), ("model", OuterFoldVote())])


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
