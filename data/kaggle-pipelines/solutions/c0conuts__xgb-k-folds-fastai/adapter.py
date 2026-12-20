"""CES adapter: Kaggle kernel c0conuts/xgb-k-folds-fastai (E70).

costa-rican-household-poverty-prediction: the poverty level of a household, scored on
heads of household. The notebook's model re-expressed as a scikit-learn Pipeline; the
notebook is not executed. Cell numbers are those of xgb-k-folds-fastai.ipynb.

  features — fitted on the training part, applied to each part apart, as the author
             treats train and test (cells 5–16):
             cat_vars become ordered categories with the training part's categories
             (cell 6, fastai 0.7 apply_cats: a holdout value unseen in training becomes
             missing, code 0 below); contin_vars filled with 0 and cast to float32
             (cell 7); 34 ratio features after the R kernel taindow/predicting-poverty-
             levels-with-r that the author credits (cell 8); household means, deviations,
             extremes, the disabled count, head-partner schooling and "technics" over
             each part's own households (cells 9–10; a household lies wholly in one part,
             20.10/9); idhogar dropped (cell 12); the new features with inf turned into 0
             and cast to float32 (cell 13); fastai 0.7 proc_df with do_scale (cells 15–16):
             every numeric column standardised by a StandardScaler fitted per column on the
             training part (sklearn_pandas DataFrameMapper([([n], StandardScaler())])), the
             categories replaced by their codes + 1.
  model    — five xgboost boosters over StratifiedKFold(5, shuffle, random_state 1) of the
             training part (cells 18–19): multi:softmax, num_class 5, eta 0.1, up to 10000
             rounds stopping after 50 on merror of the held-out fold, seed 27; each predicts
             the holdout's class, the five labels are averaged and truncated to int
             (cells 22–23).

Behaviour on today's libraries (20.10/7), the same as the E71 check gives the original,
checked against pandas 0.23.4: the flag of cell 8 ANDs the 0/1 values of four categorical
columns (pandas 3 refuses & on categoricals); group means and deviations take numeric
columns only, as the author's pandas silently did, so "technics" sums the means of
qmobilephone and v18q1 only (computer and television are categories); the disabled
count sums the values of the categorical dis. fastai 0.7 and sklearn_pandas do not run
here; their steps are restated (FastaiFeatures). xgboost 3 ignores the author's
'silent' and 'n_estimators'.

Not carried over: the shape print and the column listing (cells 3, 11), the LightGBM
cells 20–21 (markdown, never run), the submission file (cells 24–25).

Evaluation: the competition's holdout is a fifth of the households, whole (20.10/9);
macro F1 and predictions on its heads of household, as the competition scores them;
the model is trained and predicts on every person, as the author's.
"""

import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xgboost as xgb
from pandas.api.types import is_numeric_dtype
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "c0conuts/xgb-k-folds-fastai"
COMPETITION = "costa-rican-household-poverty-prediction"
TASK = "ordinal"
TARGET = "Target"
GROUP = "idhogar"
METRIC = "macro_f1"
MSS_COLUMNS = ("meaneduc", "SQBmeaned", "SQBdependency")  # 20.10/4, group key excluded
# The boosters are built inside the fold loop, out of reach of mpfi's own choice.
MODEL_PARAMS = ("learning_rate",)
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))

CAT_VARS = [
    'hacdor', 'hacapo', 'v14a', 'refrig', 'v18q', 'paredblolad', 'paredzocalo', 'paredpreb',
    'pareddes', 'paredmad', 'paredzinc', 'paredfibras', 'paredother', 'pisomoscer', 'pisocemento',
    'pisoother', 'pisonatur', 'pisonotiene', 'pisomadera', 'techozinc', 'techoentrepiso',
    'techocane', 'techootro', 'cielorazo', 'abastaguadentro', 'abastaguafuera', 'abastaguano',
    'public', 'planpri', 'noelec', 'coopele', 'sanitario1', 'sanitario2', 'sanitario3',
    'sanitario5', 'sanitario6', 'energcocinar1', 'energcocinar2', 'energcocinar3',
    'energcocinar4', 'elimbasu1', 'elimbasu2', 'elimbasu3', 'elimbasu4', 'elimbasu5',
    'elimbasu6', 'epared1', 'epared2', 'epared3', 'etecho1', 'etecho2', 'etecho3', 'eviv1',
    'eviv2', 'eviv3', 'dis', 'estadocivil1', 'estadocivil2', 'estadocivil3', 'estadocivil4',
    'estadocivil5', 'estadocivil6', 'estadocivil7', 'parentesco1', 'parentesco2', 'parentesco3',
    'parentesco4', 'parentesco5', 'parentesco6', 'parentesco7', 'parentesco8', 'parentesco9',
    'parentesco10', 'parentesco11', 'parentesco12', 'dependency', 'edjefe', 'edjefa',
    'instlevel1', 'instlevel2', 'instlevel3', 'instlevel4', 'instlevel5', 'instlevel6',
    'instlevel7', 'instlevel8', 'instlevel9', 'tipovivi1', 'tipovivi2', 'tipovivi3', 'tipovivi4',
    'tipovivi5', 'computer', 'television', 'mobilephone', 'lugar1', 'lugar2', 'lugar3', 'lugar4',
    'lugar5', 'lugar6', 'area1', 'area2']
CONTIN_VARS = [
    'v2a1', 'rooms', 'v18q1', 'r4h1', 'r4h2', 'r4h3', 'r4m1', 'r4m2', 'r4m3', 'r4t1', 'r4t2',
    'r4t3', 'tamhog', 'escolari', 'rez_esc', 'hhsize', 'male', 'female', 'hogar_nin',
    'hogar_adul', 'hogar_mayor', 'hogar_total', 'meaneduc', 'bedrooms', 'overcrowding',
    'qmobilephone', 'age', 'SQBescolari', 'SQBage', 'SQBhogar_total', 'SQBedjefe',
    'SQBhogar_nin', 'SQBovercrowding', 'SQBdependency', 'SQBmeaned', 'agesq']
NEW_FEATURES = [
    'Rent_per_individual', 'Rent_per_child', 'Rent_per_over_65', 'Rent_per_room',
    'Rent_per_bedrooms', 'Proportion_under_12', 'Proportion_under_12_male',
    'Proportion_under_12_female', 'Proportion_male', 'Proportion_female', 'Rooms_per_individual',
    'Rooms_per_child', 'Tablets_per_individual', 'Tablets_per_child',
    'Years_schooling_per_individual', 'Years_schooling_per_adult', 'Years_schooling_per_child',
    'Proportion_under_19', 'Proportion_over_19', 'Proportion_under_65', 'Proportion_over_65',
    'Bedrooms_per_individual', 'Bedrooms_per_child', 'Bedrooms_per_over_65',
    'Extreme_conditions_flag', 'bedrooms_to_rooms', 'tamhog_to_rooms', 'tamhog_to_bedrooms',
    'r4t3_to_tamhog', 'hhsize_to_rooms', 'hhsize_to_bedrooms', 'rent_to_hhsize',
    'qmobilephone_to_r4t3', 'qmobilephone_to_v18q1', 'escolari_mean', 'age_mean', 'male_mean',
    'meaneduc_mean', 'SQBdependency_mean', 'escolari_std', 'age_std', 'escolari_min', 'age_min',
    'escolari_max', 'age_max', 'dis_sum', 'head_partner_escolari', 'technics']
XGB_PARAMS = {'learning_rate': 0.1, 'n_estimators': 1000, 'objective': 'multi:softmax',
              'eval_metric': 'merror', 'silent': 1, 'num_class': 5}


def _ratios(df: pd.DataFrame) -> None:
    """Cell 8, as written (Rent_per_over_65 and Bedrooms_per_over_65 divide by r4t3)."""
    df['Rent_per_individual'] = df['v2a1']/df['r4t3']
    df['Rent_per_child'] = df['v2a1']/df['r4t1']
    df['Rent_per_over_65'] = df['v2a1']/df['r4t3']
    df['Rent_per_room'] = df['v2a1']/df['rooms']
    df['Rent_per_bedrooms'] = df['v2a1']/df['bedrooms']
    df['Proportion_under_12'] = df['r4t1']/df['r4t3']
    df['Proportion_under_12_male'] = df['r4h1']/df['r4t3']
    df['Proportion_under_12_female'] = df['r4m1']/df['r4t3']
    df['Proportion_male'] = df['r4h3']/df['r4t3']
    df['Proportion_female'] = df['r4m3']/df['r4t3']
    df['Rooms_per_individual'] = df['rooms']/df['r4t3']
    df['Rooms_per_child'] = df['rooms']/df['r4t1']
    df['Tablets_per_individual'] = df['v18q1']/df['r4t3']
    df['Tablets_per_child'] = df['v18q1']/df['r4t1']
    df['Years_schooling_per_individual'] = df['escolari']/df['r4t3']
    df['Years_schooling_per_adult'] = df['escolari']/(df['r4t3']-df['r4t1'])
    df['Years_schooling_per_child'] = df['escolari']/df['r4t1']
    df['Proportion_under_19'] = df['hogar_nin']/df['r4t3']
    df['Proportion_over_19'] = df['hogar_adul']/df['r4t3']
    df['Proportion_under_65'] = (df['hogar_total']-df['hogar_mayor'])/df['r4t3']
    df['Proportion_over_65'] = df['hogar_mayor']/df['r4t3']
    df['Bedrooms_per_individual'] = df['bedrooms']/df['r4t3']
    df['Bedrooms_per_child'] = df['bedrooms']/df['r4t1']
    df['Bedrooms_per_over_65'] = df['bedrooms']/df['r4t3']
    df['Extreme_conditions_flag'] = (df['abastaguano'].astype(int) & df['noelec'].astype(int)
                                     & df['sanitario1'].astype(int) & df['energcocinar1'].astype(int))
    df['bedrooms_to_rooms'] = df['bedrooms']/df['rooms']
    df['tamhog_to_rooms'] = df['tamhog']/df['rooms']
    df['tamhog_to_bedrooms'] = df['tamhog']/df['bedrooms']
    df['r4t3_to_tamhog'] = df['r4t3']/df['tamhog']
    df['hhsize_to_rooms'] = df['hhsize']/df['rooms']
    df['hhsize_to_bedrooms'] = df['hhsize']/df['bedrooms']
    df['rent_to_hhsize'] = df['v2a1']/df['hhsize']
    df['qmobilephone_to_r4t3'] = df['qmobilephone']/df['r4t3']
    df['qmobilephone_to_v18q1'] = df['qmobilephone']/df['v18q1']


def _households(df: pd.DataFrame) -> pd.DataFrame:
    """Cells 9–10 over the households of one part."""
    groupper = df.groupby('idhogar')
    interactions = (pd.DataFrame(dict(
                    head_partner_escolari=df.parentesco2.astype(int) * df.escolari.astype(int)))
                    .groupby(df.idhogar)
                    .max())
    my_features = (groupper.mean(numeric_only=True)[['escolari', 'age', 'male', 'meaneduc', 'SQBdependency']]
                   .join(groupper.std(numeric_only=True)[['escolari', 'age']], rsuffix='_std')
                   .join(groupper[['escolari', 'age']].min(), rsuffix="_min")
                   .join(groupper[['escolari', 'age']].max(), rsuffix="_max")
                   .join(groupper[['dis']].agg(lambda d: d.astype(int).sum()))
                   .join(interactions)
                   .join(groupper[['computer', 'television', 'qmobilephone', 'v18q1']].mean(numeric_only=True)
                         .sum(axis=1).rename('technics')))
    my_features.rename(columns={'escolari': 'escolari_mean', 'age': 'age_mean', 'male': 'male_mean',
                                'dis': 'dis_sum', 'meaneduc': 'meaneduc_mean',
                                'SQBdependency': 'SQBdependency_mean'}, inplace=True)
    return df.merge(my_features, how='left', left_on='idhogar', right_on='idhogar')


class FastaiFeatures(BaseEstimator, TransformerMixin):
    """Cells 6–16: categories and scalers of the training part, features of each part."""

    def _engineer(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()
        for v in CAT_VARS:
            df[v] = pd.Categorical(df[v], categories=self.categories_[v], ordered=True)
        for v in CONTIN_VARS:
            df[v] = df[v].fillna(0).astype('float32')
        _ratios(df)
        df = _households(df)
        df.drop('idhogar', axis=1, inplace=True)
        for v in NEW_FEATURES:
            df[v] = df[v].replace([np.inf, -np.inf], np.nan).fillna(0).astype('float32')
        return df.set_index('Id')[CAT_VARS + CONTIN_VARS + NEW_FEATURES]

    def fit(self, X: pd.DataFrame, y: Any = None) -> "FastaiFeatures":
        self.categories_ = {v: X[v].astype('category').cat.categories for v in CAT_VARS}
        df = self._engineer(X)
        self.scaled_ = [n for n in df.columns if is_numeric_dtype(df[n])]
        self.scalers_ = [StandardScaler().fit(df[[n]].values) for n in self.scaled_]
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = self._engineer(X)
        df[self.scaled_] = np.hstack([s.transform(df[[n]].values) for n, s in zip(self.scaled_, self.scalers_)])
        for n, c in df.items():
            if not is_numeric_dtype(c):
                df[n] = c.cat.codes + 1
        return df


class FoldXGB(ClassifierMixin, BaseEstimator):
    """Cells 18–19 and 22: a booster per stratified fold, their labels averaged and truncated."""

    def __init__(self, n_splits: int = 5, fold_seed: int = 1, learning_rate: float = 0.1,
                 random_state: int = 27) -> None:
        self.n_splits = n_splits
        self.fold_seed = fold_seed
        self.learning_rate = learning_rate
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y: Any) -> "FoldXGB":
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        data = np.array(X)
        kf = StratifiedKFold(n_splits=self.n_splits, shuffle=True, random_state=self.fold_seed)
        params = {**XGB_PARAMS, 'learning_rate': self.learning_rate, 'seed': self.random_state,
                  'nthread': N_JOBS}
        self.boosters_ = []
        for train_index, test_index in kf.split(X, y):
            d_train = xgb.DMatrix(data[train_index], y[train_index])
            d_valid = xgb.DMatrix(data[test_index], y[test_index])
            self.boosters_.append(xgb.train(params, d_train, num_boost_round=10000,
                                            evals=[(d_valid, 'eval')], verbose_eval=False,
                                            early_stopping_rounds=50))
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        d_test = xgb.DMatrix(np.array(X))
        total = sum(booster.predict(d_test) for booster in self.boosters_)
        return (np.asarray(total) / self.n_splits).astype(int)


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    return Pipeline([("features", FastaiFeatures()), ("model", FoldXGB())])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed, group=GROUP)
    train, held = frame.loc[~test], frame.loc[test]
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    pipeline.fit(train.drop(columns=[TARGET]), train[TARGET].to_numpy())
    heads = (held['parentesco1'] == 1).to_numpy()
    predicted = pipeline.predict(held.drop(columns=[TARGET]))[heads]
    metric = f1_score(held[TARGET].to_numpy()[heads], predicted, average='macro')
    return RunResult(float(metric), held.index[heads].to_numpy(), predicted)
