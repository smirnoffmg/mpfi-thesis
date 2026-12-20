"""CES adapter: Kaggle kernel nanyoci/costa-rica-final-notebook (E70, 06.11.2026).

costa-rican-household-poverty-prediction: the poverty level of a household, scored on
heads of household. The notebook's hard vote of XGBoost, random forests and LightGBM
re-expressed as a scikit-learn Pipeline; the notebook is not executed. Cell numbers are
those of costa-rica-final-notebook.ipynb.

  features — the author's cleaning and feature code, kept as written, over the training
             part and the holdout together, as the author runs it over train and test
             appended (cell 8): rez_esc set to 0 outside ages 7–19, then all gaps 0, and
             the one value above 5 set to 1 (cells 21, 25, 28); v18q1 and v2a1 gaps 0
             (cells 32, 36); a missing meaneduc filled with the mean schooling of the
             household's adults (18+), else 0, and SQBmeaned with its square (cells 38–48);
             yes/no of dependency, edjefe, edjefa as 1/0 and edjef their maximum (cell 57);
             integer v18q1 and rez_esc (cell 61); idhogar label encoded over all rows, ratio
             and difference features, means and counts over the adults of a household
             (cell 63); one-hot groups turned into label codes (cell 64); averages by
             region over every row (cell 65); adults per household and more ratios
             (cell 67); duplicated columns dropped (cell 69).
  model    — heads of household only (cell 77), balanced class weights (cell 79).
             Feature selection (cells 80–84): a default XGBClassifier and a default
             LGBMClassifier fitted on 70 % of the heads (rows drawn from numpy's global
             generator, seeded 217 in cell 0) with early stopping after 500 rounds on the
             author's macro F1, and a default RandomForestClassifier on all heads; each
             model's columns of zero importance are dropped for its family. Then (cells
             86–87) sixteen XGBClassifier (multi:softmax, 300 trees, max_depth 35,
             eta 0.15, gamma 2.5, ...; random_state 217+i), each on 80 % of the heads with
             weights and early stopping; eight RandomForestClassifier (500 trees,
             min_samples_leaf 2, min_impurity_decrease 1e-3, balanced; random_state 217+i)
             on all heads; nine LGBMClassifier (300 trees, max_depth 45, 20 leaves,
             balanced, ...; random_state 217+i), each on 80 % of the heads with early
             stopping. The submission (cells 88–91) is the hard vote of the first 7 XGBoost,
             8 forests and 9 LightGBM: the row-wise mode of the 24 labels, the median of
             tied modes cast to int; test rows get gaps 0 before prediction.

Seeds: the run's seed s moves the global generator to 217+s and every random_state to
217+s(+i), so seed 0 is the author's run. XGBoost models 8–16 never reach the vote; their
row draws are kept (they move the generator before the LightGBM draws), their fits are not.

Behaviour on today's libraries (20.10/7), the same as the E71 check gives the original:
pandas 3 has no DataFrame.append (pd.concat); the adults count of cell 67 takes the first
column of the groupby count (the whole table no longer fits one column); xgboost takes
early stopping and the metric on the estimator, with the author's metric wrapped to
(y_true, y_pred); LightGBM takes early stopping as a callback and no verbose in fit.
LightGBM 4 hands a custom multiclass metric an (n, 4) matrix, which the author's
reshape(4, -1) scrambles; early stopping still ends on the first metric, the built-in
multi_logloss, because 500 rounds exceed the 300 trees. xgboost minimizes a custom metric
whose name is not on its list of maximized ones, so every XGBoost keeps the iteration of
the lowest validation macro F1 (one or two trees at seed 0). The unknown `silent` reaches
LightGBM as a parameter and is ignored with a warning, as in the original.

The author predicts every test row and the competition scores heads of household; the
vote is row-wise, so the adapter predicts the heads alone.

Not carried over: displays, EDA prints and the tenure plot (cell 34), the intermediate CSV
files (cells 70–74), the submission file itself.

Evaluation: the competition's holdout is a fifth of the households, whole (20.10/9);
macro F1 and predictions on its heads of household, as the competition scores them.
"""

import os
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder
from sklearn.utils import class_weight

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "nanyoci/costa-rica-final-notebook"
COMPETITION = "costa-rican-household-poverty-prediction"
TASK = "ordinal"
TARGET = "Target"
GROUP = "idhogar"
METRIC = "macro_f1"
MSS_COLUMNS = ("meaneduc", "SQBmeaned", "SQBdependency")  # 20.10/4, group key excluded
# The size of each family in the vote; the boosters and forests are built in fit.
MODEL_PARAMS = ("n_xgbs", "n_rfs", "n_lgbs")
SPLIT_SEED = kaggle.SPLIT_SEED
AUTHOR_SEED = 217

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
NOT_FEATURES = ["Id", "idhogar", "parentesco1"]
XGB_PARAMS = {'n_estimators': 300, 'learning_rate': 0.15, 'max_depth': 35, 'eta': 0.15,
              'objective': 'multi:softmax', 'min_child_weight': 2, 'num_class': 4, 'gamma': 2.5,
              'colsample_bylevel': 1, 'subsample': 0.95, 'colsample_bytree': 0.85, 'reg_lambda': 0.35}
RF_PARAMS = {"max_depth": None, "n_estimators": 500, "min_impurity_decrease": 1e-3,
             "min_samples_leaf": 2, "class_weight": "balanced"}
LGB_PARAMS = {'max_depth': 45, "learning_rate": 0.15, 'objective': 'multiclass', 'silent': True,
              'n_estimators': 300, 'class_weight': 'balanced', 'colsample_bytree': 0.89,
              'min_child_samples': 90, 'num_leaves': 20, 'subsample': 0.96}
N_XGB_FITTED = 16
STOPPING_ROUNDS = 500


def _clean(df: pd.DataFrame) -> pd.DataFrame:
    """Cells 21–61."""
    df.loc[((df['age'] > 19) | (df['age'] < 7)) & (df['rez_esc'].isnull()), 'rez_esc'] = 0
    df['rez_esc'] = df['rez_esc'].fillna(0)
    df.loc[df['rez_esc'] > 5, 'rez_esc'] = 8 - 7 - 0
    df['v18q1'] = df['v18q1'].fillna(0)
    df['v2a1'] = df['v2a1'].fillna(0)
    missing_meaneduc = df[df['meaneduc'].isnull() == True]  # noqa: E712
    missing_meaneduc = missing_meaneduc[['idhogar', 'age', 'escolari', 'meaneduc', 'SQBmeaned']]
    missing_meaneduc = missing_meaneduc[missing_meaneduc['age'] >= 18]
    missing_meaneduc = missing_meaneduc[['idhogar', 'escolari']]
    missing_meaneduc = missing_meaneduc.groupby(by=["idhogar"]).mean()
    result = pd.merge(df, missing_meaneduc, left_on="idhogar", right_index=True, how="left", sort=False)
    result['meaneduc'] = result['meaneduc'].fillna(result['escolari_y'])
    result['meaneduc'] = result['meaneduc'].fillna(0)
    result['SQBmeaned'] = result['SQBmeaned'].fillna(result['meaneduc'] * result['meaneduc'])
    df['meaneduc'] = result['meaneduc']
    df['SQBmeaned'] = result['SQBmeaned']
    mapping_dict = {'yes': 1, "no": 0}
    df['dependency'] = df['dependency'].replace(mapping_dict).astype(np.float64)
    df['edjefe'] = df['edjefe'].replace(mapping_dict).astype("int")
    df['edjefa'] = df['edjefa'].replace(mapping_dict).astype("int")
    df['edjef'] = np.max(df[['edjefa', 'edjefe']], axis=1)
    df['v18q1'] = df['v18q1'].astype("int")
    df['rez_esc'] = df['rez_esc'].astype("int")
    return df


def _do_features(df: pd.DataFrame) -> pd.DataFrame:
    """Cell 63."""
    df['idhogar'] = LabelEncoder().fit_transform(df['idhogar'])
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
    return df


def _ohe_to_le(df: pd.DataFrame) -> pd.DataFrame:
    """Cell 64."""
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
    """Cell 65."""
    tmp_df = pd.concat([df_[(['lugar_LE', 'idhogar'] + COLS_NUMS)],
                        pd.get_dummies(df_[COLS_2_OHE], columns=COLS_2_OHE)], axis=1)
    geo_agg = tmp_df.groupby(['lugar_LE', 'idhogar']).mean().groupby('lugar_LE').mean().astype(np.float32)
    geo_agg.columns = pd.Index(['geo_' + e for e in geo_agg.columns.tolist()])
    return df_.join(geo_agg, how='left', on='lugar_LE')


def _adults_and_ratios(df: pd.DataFrame) -> None:
    """Cell 67; the count of cell 67 keeps its first column (Id), as in the original's patch."""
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


class AuthorFeatures(BaseEstimator, TransformerMixin):
    """Cells 21–69 over every row at once, as the author runs them over train and test."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorFeatures":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = _clean(X.reset_index(drop=True).copy())
        df = _geo_aggs(_ohe_to_le(_do_features(df)))
        _adults_and_ratios(df)
        df = df.drop(NEEDLESS, axis=1)
        df.index = X.index
        return df


class _Truth:
    def __init__(self, y: np.ndarray) -> None:
        self.y = y

    def get_label(self) -> np.ndarray:
        return self.y


def evaluate_macroF1_xgb(predictions: np.ndarray, truth: Any) -> tuple[str, float]:
    """Cell 82."""
    pred_labels = predictions.argmax(axis=1)
    f1 = f1_score(truth.get_label(), pred_labels, average='macro')
    return ('macroF1', f1)


def _xgb_metric(y_true: Any, y_pred: Any) -> float:
    """The author's metric under xgboost's (y_true, y_pred); multi:softmax labels become one-hot."""
    y_pred = np.asarray(y_pred)
    if y_pred.ndim == 1:
        y_pred = np.eye(4)[y_pred.astype(int)]
    return evaluate_macroF1_xgb(y_pred, _Truth(np.asarray(y_true)))[1]


def evaluate_macroF1_lgb(truth: Any, predictions: np.ndarray) -> tuple[str, float, bool]:
    """Cell 84, as written: on LightGBM 4's (n, 4) matrix the reshape scrambles the rows."""
    pred_labels = predictions.reshape(4, -1).argmax(axis=0)
    f1 = f1_score(truth, pred_labels, average='macro')
    return ('macroF1', f1, True)


class HardVote(ClassifierMixin, BaseEstimator):
    """Cells 79–90: family-wise feature selection, 16 XGBoost, 8 forests, 9 LightGBM, a hard vote."""

    def __init__(self, n_xgbs: int = 7, n_rfs: int = 8, n_lgbs: int = 9, random_state: int = 0) -> None:
        self.n_xgbs = n_xgbs
        self.n_rfs = n_rfs
        self.n_lgbs = n_lgbs
        self.random_state = random_state

    def _split(self, train: pd.DataFrame, y: pd.Series, sample_weight: Any = None,
               test_percentage: float = 0.20) -> tuple[Any, ...]:
        """Cell 80, on the generator the author seeds globally."""
        test_idx = self._rng.choice(train.index, size=int(train.shape[0] * test_percentage), replace=False)
        held = train.index.isin(test_idx)
        parts = (train.loc[~held], y.loc[~held], train.loc[test_idx], y.loc[test_idx])
        if sample_weight is not None:
            return (*parts, sample_weight[~held])
        return parts

    def fit(self, X: pd.DataFrame, y: Any) -> "HardVote":
        seed = AUTHOR_SEED + self.random_state
        self._rng = np.random.RandomState(seed)
        y = pd.Series(np.asarray(y).astype(int), index=X.index)
        self.classes_ = np.unique(y)
        y_weights = class_weight.compute_sample_weight('balanced', y, indices=None)

        train_X, train_y, val_X, val_y, train_w = self._split(X, y, y_weights, test_percentage=0.30)
        xgb_sel = xgb.XGBClassifier(random_state=seed, n_jobs=N_JOBS,
                                    early_stopping_rounds=STOPPING_ROUNDS, eval_metric=_xgb_metric)
        xgb_sel.fit(train_X, train_y, sample_weight=train_w, eval_set=[(val_X, val_y)], verbose=False)
        self.useless_xgb_ = train_X.columns[xgb_sel.feature_importances_ == 0].tolist()
        rf_sel = RandomForestClassifier(random_state=seed, n_jobs=N_JOBS)
        rf_sel.fit(X, y)
        self.useless_rf_ = X.columns[rf_sel.feature_importances_ == 0].tolist()
        lgb_sel = lgb.LGBMClassifier(random_state=seed, n_jobs=N_JOBS)
        lgb_sel.fit(train_X, train_y, sample_weight=train_w, eval_set=[(val_X, val_y)],
                    eval_metric=evaluate_macroF1_lgb,
                    callbacks=[lgb.early_stopping(STOPPING_ROUNDS, verbose=False)])
        self.useless_lgb_ = X.columns[lgb_sel.feature_importances_ == 0].tolist()

        self.xgbs_ = []
        for i in range(max(N_XGB_FITTED, self.n_xgbs)):
            train_X, train_y, val_X, val_y, train_w = self._split(
                X.drop(columns=self.useless_xgb_), y, sample_weight=y_weights)
            if i >= self.n_xgbs:
                continue
            model = xgb.XGBClassifier(random_state=seed + i, n_jobs=N_JOBS,
                                      early_stopping_rounds=STOPPING_ROUNDS, eval_metric=_xgb_metric,
                                      **XGB_PARAMS)
            model.fit(train_X, train_y, sample_weight=train_w, eval_set=[(val_X, val_y)], verbose=False)
            self.xgbs_.append(model)
        self.rfs_ = []
        for i in range(self.n_rfs):
            rf = RandomForestClassifier(random_state=seed + i, n_jobs=N_JOBS, **RF_PARAMS)
            rf.fit(X.drop(self.useless_rf_, axis=1), y)
            self.rfs_.append(rf)
        self.lgbs_ = []
        for i in range(self.n_lgbs):
            model = lgb.LGBMClassifier(random_state=seed + i, n_jobs=N_JOBS, **LGB_PARAMS)
            train_X, train_y, val_X, val_y = self._split(X.drop(columns=self.useless_lgb_), y)
            model.fit(train_X, train_y, eval_set=[(val_X, val_y)], eval_metric=evaluate_macroF1_lgb,
                      callbacks=[lgb.early_stopping(STOPPING_ROUNDS, verbose=False)])
            self.lgbs_.append(model)
        del self._rng
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Cells 88–90: hard predictions of every model, row-wise mode, median of tied modes."""
        all_predictions = []
        all_predictions.extend(m.predict(X.drop(columns=self.useless_xgb_).fillna(0)) for m in self.xgbs_)
        all_predictions.extend(m.predict(X.drop(columns=self.useless_rf_).fillna(0)) for m in self.rfs_)
        all_predictions.extend(m.predict(X.drop(columns=self.useless_lgb_).fillna(0)) for m in self.lgbs_)
        combined = pd.DataFrame(np.vstack(all_predictions).transpose()).mode(axis=1)
        return combined.median(axis=1).astype('int').to_numpy()


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    return Pipeline([("features", AuthorFeatures()), ("model", HardVote())])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed, group=GROUP)
    train, held = frame.loc[~test], frame.loc[test]
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    prepare, model = pipeline[:-1], pipeline.steps[-1][1]
    features = prepare.fit_transform(pd.concat([train, held]).drop(columns=[TARGET]))
    fit_rows, held_rows = features.iloc[:len(train)], features.iloc[len(train):]
    heads_fit = (fit_rows['parentesco1'] == 1).to_numpy()
    heads_held = (held_rows['parentesco1'] == 1).to_numpy()
    model.fit(fit_rows[heads_fit].drop(columns=NOT_FEATURES), train[TARGET].to_numpy()[heads_fit] - 1)
    predicted = model.predict(held_rows[heads_held].drop(columns=NOT_FEATURES)) + 1
    metric = f1_score(held[TARGET].to_numpy()[heads_held], predicted, average='macro')
    return RunResult(float(metric), held.index[heads_held].to_numpy(), predicted)
