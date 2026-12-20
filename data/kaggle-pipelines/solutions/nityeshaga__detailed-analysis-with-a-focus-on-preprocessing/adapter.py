"""CES adapter: Kaggle kernel nityeshaga/detailed-analysis-with-a-focus-on-preprocessing (E70, 03.11.2026).

costa-rican-household-poverty-prediction: the poverty level of a household, scored on
heads of household. The notebook's submission LightGBM re-expressed as a scikit-learn
Pipeline; the notebook is not executed. Cell numbers are those of the .ipynb.

  features — the author's preprocessing, kept as written, over train and test rows
             together as the author's `all_data` (cell 3): the training part first,
             the holdout after. Id dropped (cell 3); 16 dwelling columns dropped
             (cell 76); dependency/edjefe/edjefa 'no'/'yes' → 0/1, then float32
             (cell 85); v2a1 and v18q1 gaps → 0, meaneduc and SQBmeaned gaps → their
             mean over every row (cells 107, 111, 113); rez_esc dropped (cell 116);
             WallQual, RoofQual, FloorQual, EducationLevel from the one-hot groups,
             which are then dropped (cells 118–119); redundant columns dropped
             (cell 121); RentPerRoom, AdultsPerRoom, AdultsPerBedroom (cell 124);
             mean, max, min, sum and population std of 25 individual columns per
             household merged in, the individual columns dropped (cells 125–127; the
             author names the new columns from the sorted MultiIndex levels, so the
             names do not match the statistics — kept, the model sees the same
             columns in the same order); idhogar dropped (cell 130).
  model    — LGBMClassifier(class_weight='balanced', boosting_type='dart',
             drop_rate=0.9, min_data_in_leaf=100, max_bin=255, n_estimators=500,
             bagging_fraction=0.01, min_sum_hessian_in_leaf=1, importance_type='gain',
             learning_rate=0.1, max_depth=-1, num_leaves=31), fitted on every person
             of the training part (cells 150–152), as the section "Submission Models"
             names it; prediction cast to int (cell 152).

The author leaves the LightGBM seed unset (library default seeds; dart drops trees at
random); by the decision of 01.11 (a) it is seeded here with the model seed, and the
original with fixed seeds (original-env/patches.md).

Not carried over: EDA and plots (cells 4–75, 79–98, 102, 105, 109), the fold loops of
LightGBM and XGBoost with their averaged submissions (cells 138–145: experiments whose
submissions the "Submission Models" section replaces; the XGBoost and stacked
submission cells 155–158 are commented out by the author), submission files.

Behaviour on today's libraries (20.10/7), the same as the E71 check gives the original:
strings are object columns, as pandas read them in 2018; the author's
`all_data.loc[:, col].fillna(..., inplace=True)` filled the column in 2018 pandas and is
a no-op under copy-on-write, so the gaps are filled as the author's pandas did.

Evaluation: the competition's holdout is a fifth of the households, whole (20.10/9);
macro F1 and predictions on its heads of household, as the competition scores them.
"""

import os
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.metrics import f1_score
from sklearn.pipeline import Pipeline

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "nityeshaga/detailed-analysis-with-a-focus-on-preprocessing"
COMPETITION = "costa-rican-household-poverty-prediction"
TASK = "ordinal"
TARGET = "Target"
GROUP = "idhogar"
METRIC = "macro_f1"
MSS_COLUMNS = ("meaneduc", "SQBmeaned", "SQBdependency")  # 20.10/4, group key excluded
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))

USELESS = ['sanitario1', 'sanitario6',
           'elimbasu4', 'elimbasu5', 'elimbasu6',
           'techozinc', 'techoentrepiso', 'techocane', 'techootro',
           'abastaguadentro', 'abastaguafuera', 'abastaguano',
           'public', 'planpri', 'noelec', 'coopele']
DUMMIES = ['epared1', 'epared2', 'epared3',
           'etecho1', 'etecho2', 'etecho3',
           'eviv1', 'eviv2', 'eviv3',
           'instlevel1', 'instlevel2', 'instlevel3', 'instlevel4', 'instlevel5',
           'instlevel6', 'instlevel7', 'instlevel8', 'instlevel9']
REDUNDANT = ['r4t1', 'r4t2', 'r4t3', 'tamhog', 'tamviv', 'hhsize', 'r4t3', 'v18q', 'mobilephone']
IND_BOOL = ['dis', 'male', 'female', 'estadocivil1', 'estadocivil2', 'estadocivil3',
            'estadocivil4', 'estadocivil5', 'estadocivil6', 'estadocivil7',
            'parentesco1', 'parentesco2', 'parentesco3', 'parentesco4', 'parentesco5',
            'parentesco6', 'parentesco7', 'parentesco8', 'parentesco9', 'parentesco10',
            'parentesco11', 'parentesco12', 'EducationLevel']
IND_ORDERED = ['escolari', 'age']


def _std_0(x: pd.Series) -> float:
    return x.std(ddof=0)


class AuthorFeatures(BaseEstimator, TransformerMixin):
    """Cells 3, 76–127, 130 over every row at once, as the author's all_data."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorFeatures":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        all_data = X.astype({c: object for c in X.columns if pd.api.types.is_string_dtype(X[c])})
        all_data = all_data.drop(columns=['Id']).reset_index(drop=True)
        all_data = all_data.drop(columns=USELESS)
        yes_no_map = {'no': 0, 'yes': 1}
        for column in ['dependency', 'edjefe', 'edjefa']:
            all_data[column] = all_data[column].replace(yes_no_map).astype(np.float32)
        all_data['v2a1'] = all_data['v2a1'].fillna(0)
        all_data['v18q1'] = all_data['v18q1'].fillna(0)
        all_data['meaneduc'] = all_data['meaneduc'].fillna(all_data['meaneduc'].mean())
        all_data['SQBmeaned'] = all_data['SQBmeaned'].fillna(all_data['SQBmeaned'].mean())
        all_data = all_data.drop(columns=['rez_esc'])
        all_data['WallQual'] = all_data['epared1'] + 2*all_data['epared2'] + 3*all_data['epared3']
        all_data['RoofQual'] = all_data['etecho1'] + 2*all_data['etecho2'] + 3*all_data['etecho3']
        all_data['FloorQual'] = all_data['eviv1'] + 2*all_data['eviv2'] + 3*all_data['eviv3']
        all_data['EducationLevel'] = sum(
            (i + 1) * all_data[f'instlevel{i + 1}'] for i in range(9)
        )
        all_data = all_data.drop(columns=DUMMIES)
        all_data = all_data.drop(columns=REDUNDANT)
        all_data['RentPerRoom'] = all_data['v2a1'] / all_data['rooms']
        all_data['AdultsPerRoom'] = all_data['hogar_adul'] / all_data['rooms']
        all_data['AdultsPerBedroom'] = all_data['hogar_adul'] / all_data['bedrooms']
        f = _std_0
        f.__name__ = 'std_0'
        ind_agg = all_data.groupby('idhogar')[IND_ORDERED + IND_BOOL].agg(['mean', 'max', 'min', 'sum', f])
        ind_agg.columns = pd.Index([f'{col}-{stat}' for col in ind_agg.columns.levels[0]
                                    for stat in ind_agg.columns.levels[1]])
        all_data = all_data.merge(ind_agg, on='idhogar', how='left')
        all_data = all_data.drop(columns=IND_BOOL + IND_ORDERED)
        return all_data.drop(columns=['idhogar'])


def build_pipeline() -> Pipeline:
    model = lgb.LGBMClassifier(class_weight='balanced', boosting_type='dart',
                               drop_rate=0.9, min_data_in_leaf=100,
                               max_bin=255,
                               n_estimators=500,
                               bagging_fraction=0.01,
                               min_sum_hessian_in_leaf=1,
                               importance_type='gain',
                               learning_rate=0.1,
                               max_depth=-1,
                               num_leaves=31,
                               n_jobs=N_JOBS,
                               verbose=-1)
    return Pipeline([("features", AuthorFeatures()), ("model", model)])


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed, group=GROUP)
    train, held = frame.loc[~test], frame.loc[test]
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    prepare, model = pipeline[:-1], pipeline.steps[-1][1]
    features = prepare.fit_transform(pd.concat([train, held]).drop(columns=[TARGET]))
    fit_rows, held_rows = features.iloc[:len(train)], features.iloc[len(train):]
    model.fit(fit_rows, train[TARGET].astype(float))
    predicted = model.predict(held_rows).astype(int)
    heads = (held['parentesco1'] == 1).to_numpy()
    metric = f1_score(held[TARGET].to_numpy()[heads], predicted[heads], average='macro')
    return RunResult(float(metric), held.index[heads].to_numpy(), predicted[heads])
