"""CES adapter: Kaggle kernel jeppbautista/eda-feature-engineering-lgbm (E70, 01.11.2026).

costa-rican-household-poverty-prediction: the poverty level of a household, scored on
heads of household. The notebook's LightGBM fold average re-expressed as an imblearn
Pipeline; the notebook is not executed. Cell numbers are those of
eda-feature-engineering-lgbm.ipynb.

  clean    — the author's cleaning of the training table only (cells 23–50): rent 0 for
             owners without rent (cell 23), the remaining rows without rent dropped (25),
             tablets and school lag 0 (30, 38), missing mean education taken from the
             person's own schooling and its square (43, 46), rows of age 0 dropped (50).
             The test table gets none of it, so this is a sampler: it acts in fit only.
  features — the author's feature code on whatever table it is given (cells 58–59 and
             86–91): dependency, edjefe and edjefa from yes/no to numbers (float16, uint8),
             ratios of rent, people, education and gadgets, quality scores of wall, roof,
             floor and water, region from the lugar one-hot, then infinities and gaps 0;
             160 household aggregates (cell 90) and the author's drop list; Id and idhogar
             dropped (cell 94). Kept as the author's code computes them: the household
             aggregates are assigned by idhogar onto a row index and come out all gaps,
             so 0; max_educ is the column maxima assigned by name, so 0 (cell 86, pandas
             of 2018); sanitary_i, cooking_i and rubbish_i compare a number with a
             string, so 0. Row-wise.
  select   — RandomForestClassifier() with the library defaults fitted on the heads of
             household, columns with importance > 0 kept in descending importance order
             (cells 100, 103–104, 109).
  resample — SMOTETomek(random_state=0) on the selected columns (cell 112).
  model    — five LGBMClassifier (multiclass, lr 0.1, 5000 trees, 16 leaves,
             min_child_samples 90, colsample_bytree 0.88, subsample 0.94 without bagging
             frequency, balanced class weights, random_state None), one per fold of
             StratifiedKFold(5, shuffle) over the resampled rows, each fitted on four
             fifths; the five predicted labels are averaged and rounded (cells 119–126).

Training rows are heads of household only (cell 92); the holdout is scored on its heads,
and every step is row-wise at prediction, so predicting the heads alone gives the same
labels the author's submission gives them.

The author seeds neither the forest nor the fold split, so his own runs differ; here the
run's model seed is given to both, as dparas01/forest-cover-prediction does (E70), and to
SMOTETomek (the author's 0 at seed 0). LightGBM keeps the author's random_state None.
Behaviour on today's libraries (20.10/7), the same as the E71 check gives the original:
strings are object columns, as pandas read them in 2018; np.max of a frame reduces over
columns, as pandas of 2018 did; the forest has today's default of 100 trees; imblearn's
fit_sample is fit_resample; LightGBM no longer takes `silent` (logging only; verbose -1).

Not carried over: EDA and plots (cells 7–83, 102), the importance printout (101), the
split of cell 114 and the printed shapes (nothing downstream reads them), the commented
XGBoost (120, 123), the submission file (127).

Evaluation: the competition's holdout is a fifth of the households, whole (20.10/9);
macro F1 and predictions on its heads of household, as the competition scores them.
"""

import os
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from imblearn import FunctionSampler
from imblearn.combine import SMOTETomek
from imblearn.pipeline import Pipeline
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "jeppbautista/eda-feature-engineering-lgbm"
COMPETITION = "costa-rican-household-poverty-prediction"
TASK = "ordinal"
TARGET = "Target"
GROUP = "idhogar"
METRIC = "macro_f1"
MSS_COLUMNS = ("meaneduc", "SQBmeaned", "SQBdependency")  # 20.10/4, group key excluded
# The fold boosters are built in fit, out of reach of mpfi's own choice of settings.
MODEL_PARAMS = ("num_leaves", "min_child_samples")
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))

COUNT_LIST = ['escolari_age', 'phone_density', 'rez_esc', 'dis', 'male', 'female', 'v2a1', 'house_qual',
              'hogar_nin', 'hogar_adul', 'hogar_mayor', 'hogar_total', 'escolari', 'estadocivil1',
              'estadocivil2', 'estadocivil3', 'estadocivil4', 'estadocivil5', 'estadocivil6', 'estadocivil7',
              'parentesco1', 'parentesco2', 'parentesco3', 'parentesco4', 'parentesco5', 'parentesco6',
              'parentesco7', 'parentesco8', 'parentesco9', 'parentesco10', 'parentesco11', 'parentesco12']
DROP = ['sanitary', 'cooking', 'rubbish', 'instlevel1', 'instlevel2', 'instlevel3', 'instlevel4', 'instlevel5',
        'instlevel6', 'instlevel7', 'instlevel8', 'instlevel9', 'sanitario1', 'sanitario2', 'sanitario3',
        'sanitario5', 'sanitario6', 'elimbasu1', 'elimbasu2', 'elimbasu3', 'elimbasu4', 'elimbasu5', 'elimbasu6',
        'tamhog', 'tamviv', 'hhsize', 'v18q', 'v14a', 'agesq', 'mobilephone', 'female', 'estadocivil1',
        'estadocivil2', 'estadocivil3', 'estadocivil4', 'estadocivil5', 'estadocivil6', 'estadocivil7',
        'parentesco2', 'parentesco3', 'parentesco4', 'parentesco5', 'parentesco6', 'parentesco7', 'parentesco8',
        'parentesco9', 'parentesco10', 'parentesco11', 'parentesco12', 'lugar1', 'lugar2', 'lugar3', 'lugar4',
        'lugar5', 'lugar6', 'agesq', 'hogar_adul', 'SQBescolari', 'SQBage', 'SQBhogar_total', 'SQBedjefe',
        'SQBhogar_nin', 'SQBovercrowding', 'SQBdependency', 'SQBmeaned', 'r4t1', 'r4t2', 'r4t3']
TO_INT = ['refrig', 'computer', 'television', 'mobilephone', 'v14a', 'v18q', 'epared1', 'epared2', 'epared3',
          'etecho1', 'etecho2', 'etecho3', 'eviv1', 'eviv2', 'eviv3', 'abastaguadentro', 'abastaguafuera',
          'abastaguano']
INSTLEVEL = [f'instlevel{i}' for i in range(1, 10)]
LGBM_PARAMS = dict(max_depth=-1, learning_rate=0.1, objective='multiclass', random_state=None, metric='None',
                   n_estimators=5000, class_weight='balanced', colsample_bytree=0.88, subsample=0.94)


def _clean_train(X: pd.DataFrame, y: Any) -> tuple[pd.DataFrame, Any]:
    X = X.copy()
    y = pd.Series(np.asarray(y), index=X.index)
    X.loc[(pd.isnull(X['v2a1']) & X['tipovivi1'] == 1), 'v2a1'] = 0
    keep = pd.notnull(X['v2a1'])
    X, y = X.loc[keep], y.loc[keep]
    X.loc[pd.isnull(X['v18q1']), 'v18q1'] = 0
    X.loc[pd.isnull(X['rez_esc']), 'rez_esc'] = 0
    X.loc[pd.isnull(X['meaneduc']), 'meaneduc'] = X.loc[pd.isnull(X['meaneduc']), 'escolari']
    X.loc[pd.isnull(X['SQBmeaned']), 'SQBmeaned'] = X.loc[pd.isnull(X['SQBmeaned']), 'meaneduc'] ** 2
    keep = X['age'] != 0
    return X.loc[keep], y.loc[keep].to_numpy()


def _mutate_columns(df: pd.DataFrame) -> None:
    df.loc[df['dependency'] == 'no', 'dependency'] = np.sqrt(df['SQBdependency'])
    df.loc[df['dependency'] == 'yes', 'dependency'] = np.sqrt(df['SQBdependency'])
    df['dependency'] = df['dependency'].astype('float16')
    df.loc[df['edjefe'] == 'no', 'edjefe'] = 0
    df.loc[df['edjefe'] == 'yes', 'edjefe'] = 4
    df['edjefe'] = df['edjefe'].astype('uint8')
    df.loc[df['edjefa'] == 'no', 'edjefa'] = 0
    df.loc[df['edjefa'] == 'yes', 'edjefa'] = 4
    df['edjefa'] = df['edjefa'].astype('uint8')


def _reverse_label_encoding(x: pd.DataFrame, cols: list[str]) -> pd.Series:
    """The author's row-wise apply: the digit of the first column equal to 1, else a gap."""
    out = pd.Series(np.nan, index=x.index)
    for c in reversed(cols):
        out[x[c] == 1] = int(c[-1])
    return out.astype('int64') if out.notna().all() else out


def _feature_engineer(x: pd.DataFrame) -> None:
    x['escolari_age'] = x['escolari'] / x['age']
    for c in TO_INT:
        x[c] = x[c].astype(int)
    x[INSTLEVEL] = x[INSTLEVEL].apply(pd.to_numeric)
    x['appliances'] = (x['refrig'] + x['computer'] + x['television'])
    x['rent_by_hhsize'] = x['v2a1'] / x['hhsize']
    x['rent_by_people'] = x['v2a1'] / x['r4t3']
    x['rent_by_rooms'] = x['v2a1'] / x['rooms']
    x['rent_by_living'] = x['v2a1'] / x['tamviv']
    x['rent_by_minor'] = x['v2a1'] / x['hogar_nin']
    x['rent_by_adult'] = x['v2a1'] / x['hogar_adul']
    x['rent_by_dep'] = x['v2a1'] / x['dependency']
    x['rent_by_head_educ'] = x['v2a1'] / (x['edjefe'] + x['edjefa'])
    x['rent_by_educ'] = x['v2a1'] / x['meaneduc']
    x['rent_by_numPhone'] = x['v2a1'] / x['qmobilephone']
    x['rent_by_gadgets'] = x['v2a1'] / (x['computer'] + x['mobilephone'] + x['v18q'])
    x['rent_by_num_gadgets'] = x['v2a1'] / (x['v18q1'] + x['qmobilephone'])
    x['rent_by_appliances'] = x['v2a1'] / x['appliances']
    x['under12'] = x['r4t1'] / x['r4t3']
    x['under12_male'] = x['r4h1'] / x['r4t3']
    x['under12_female'] = x['r4m1'] / x['r4t3']
    x['Proportion_male'] = x['r4h3'] / x['r4t3']
    x['Proportion_female'] = x['r4m3'] / x['r4t3']
    x['tablet_density'] = x['v18q1'] / x['r4t3']
    x['phone_density'] = x['qmobilephone'] / x['r4t3']
    x['wall_qual'] = x['epared3'] - x['epared1']
    x['roof_qual'] = x['etecho3'] - x['etecho1']
    x['floor_qual'] = x['eviv3'] - x['eviv1']
    x['water_qual'] = x['abastaguadentro'] - x['abastaguano']
    x['house_qual'] = x['wall_qual'] + x['roof_qual'] + x['floor_qual']
    x['person_per_room'] = x['hhsize'] / x['rooms']
    x['person_per_appliances'] = x['hhsize'] / x['appliances']
    x['educ_qual'] = ((1 * x['instlevel1']) + (2 * x['instlevel2']) + (3 * x['instlevel3']) + (4 * x['instlevel4'])
                      + (5 * x['instlevel5']) + (6 * x['instlevel6']) + (7 * x['instlevel7'])
                      + (8 * x['instlevel8']) + (9 * x['instlevel9']))
    x['educ_by_individual'] = x['escolari'] / x['r4t3']
    x['educ_by_adult'] = x['escolari'] / (x['r4t3'] - x['r4t1'])
    x['educ_by_child'] = x['escolari'] / x['r4t1']
    # The maxima, named edjefa/edjefe, meet the row index on assignment: gaps, 0 below.
    x['max_educ'] = np.max(x[['edjefa', 'edjefe']], axis=0)
    x['sanitary'] = _reverse_label_encoding(x, ['sanitario1', 'sanitario2', 'sanitario3', 'sanitario5', 'sanitario6'])
    x['cooking'] = _reverse_label_encoding(x, ['energcocinar1', 'energcocinar2', 'energcocinar3', 'energcocinar4'])
    x['rubbish'] = _reverse_label_encoding(x, ['elimbasu1', 'elimbasu2', 'elimbasu3', 'elimbasu4', 'elimbasu5',
                                               'elimbasu6'])
    x['region'] = _reverse_label_encoding(x, ['lugar1', 'lugar2', 'lugar3', 'lugar4', 'lugar5', 'lugar6'])
    # The author's rate_* compare these numbers with strings like 'sanitario2': always 0.
    x['sanitary_i'] = 0
    x['cooking_i'] = 0
    x['rubbish_i'] = 0
    x['zone'] = x['area1'] - x['area2']
    x.replace([np.inf, -np.inf], 0, inplace=True)
    x.fillna(0, inplace=True)


def _agg_features(y: pd.DataFrame) -> pd.DataFrame:
    for item in COUNT_LIST:
        for agg_m in ['mean', 'std', 'min', 'max', 'sum']:
            id_agg = y[item].groupby(y['idhogar']).agg(agg_m)
            y[item + '_' + agg_m + '_idhogar'] = id_agg
    y.drop(DROP, inplace=True, axis=1)
    y.replace([np.inf, -np.inf], 0, inplace=True)
    y.fillna(0, inplace=True)
    return y


class AuthorFeatures(BaseEstimator, TransformerMixin):
    """Cells 58–59, 86–92 and 94 on the table given."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorFeatures":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        x = X.astype({c: object for c in X.columns if pd.api.types.is_string_dtype(X[c])}).copy()
        _mutate_columns(x)
        _feature_engineer(x)
        x = _agg_features(x)
        x.fillna(value=0, inplace=True)
        return x.drop(['Id', 'idhogar'], axis=1)


class ForestSelect(BaseEstimator, TransformerMixin):
    """Cells 100, 103–104: columns a default forest gives importance, by importance."""

    def __init__(self, random_state: int = 0) -> None:
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y: Any) -> "ForestSelect":
        clf = RandomForestClassifier(random_state=self.random_state)
        clf.fit(X, np.asarray(y))
        name = np.array(X.columns.values.tolist())
        df_imp = pd.DataFrame({'feature': name, 'importance': clf.feature_importances_})
        df_imp = df_imp.sort_values(by='importance', ascending=False)
        self.columns_ = df_imp.loc[(df_imp['importance'] > 0), 'feature'].tolist()
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return X[self.columns_]


class FoldLightGBM(ClassifierMixin, BaseEstimator):
    """Cells 119–126: one LightGBM per fold of the resampled rows, labels averaged and rounded."""

    def __init__(self, n_splits: int = 5, num_leaves: int = 16, min_child_samples: int = 90,
                 random_state: int = 0) -> None:
        self.n_splits = n_splits
        self.num_leaves = num_leaves
        self.min_child_samples = min_child_samples
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y: Any) -> "FoldLightGBM":
        X = pd.DataFrame(X).reset_index(drop=True)
        y = pd.Series(np.asarray(y))
        self.classes_ = np.unique(y)
        skf = StratifiedKFold(n_splits=self.n_splits, shuffle=True, random_state=self.random_state)
        self.models_ = []
        for train_index, _ in skf.split(X, y):
            model = lgb.LGBMClassifier(**LGBM_PARAMS, num_leaves=self.num_leaves,
                                       min_child_samples=self.min_child_samples, n_jobs=N_JOBS, verbose=-1)
            model.fit(X.iloc[train_index], y.iloc[train_index])
            self.models_.append(model)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return np.array([m.predict(X) for m in self.models_]).mean(axis=0).round().astype(int)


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
        ("clean", FunctionSampler(func=_clean_train, validate=False)),
        ("features", AuthorFeatures()),
        ("select", ForestSelect()),
        ("resample", SMOTETomek(random_state=0)),
        ("model", FoldLightGBM()),
    ])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed, group=GROUP)
    train, held = frame.loc[~test], frame.loc[test]
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    heads_fit = (train['parentesco1'] == 1).to_numpy()
    heads_held = (held['parentesco1'] == 1).to_numpy()
    pipeline.fit(train.loc[heads_fit].drop(columns=[TARGET]), train[TARGET].to_numpy()[heads_fit])
    predicted = pipeline.predict(held.loc[heads_held].drop(columns=[TARGET]))
    metric = f1_score(held[TARGET].to_numpy()[heads_held], predicted, average='macro')
    return RunResult(float(metric), held.index[heads_held].to_numpy(), predicted)
