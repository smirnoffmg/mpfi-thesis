"""CES adapter: Kaggle kernel kuriyaman1002/reduce-features-140-85-keeping-f1-score (31.10.2026).

costa-rican-household-poverty-prediction: the poverty level of a household, scored on
heads of household. The notebook's LightGBM re-expressed as a scikit-learn Pipeline;
the notebook is not executed. Cell numbers are those of the .ipynb.

  features — the author's code, kept as written, applied to each part apart, as cell 6
             does train and test: data_cleaning (cell 5, from katacs): dependency as the
             root of SQBdependency, gaps of rez_esc, v18q1 and v2a1 set to 0, edjefe and
             edjefa merged into edjefx by np.select, a missing meaneduc set to the mean
             escolari of the household's rows that miss it (SQBmeaned to its square);
             parentesco1 dropped (cell 8); epared, etecho, eviv and instlevel one-hot
             groups turned into the position of their largest column (cells 10–11); the
             needless, SQB and parentesco columns of cell 13 dropped; Id and idhogar
             dropped (cell 16). Every step looks at one row or one household, and the
             holdout keeps households whole, so nothing is fitted.
  model    — LGBMClassifier(boosting_type='dart', objective='multiclassova',
             class_weight='balanced', random_state=0) on the heads of household (cell 8)
             of 90 % of the training part: train_test_split(test_size=0.1,
             random_state=0) of cell 17 (in `run`, its seed fixed at the author's 0; the
             model seed moves the LightGBM seed only, which in dart draws the dropped
             trees).

Not carried over: the shape prints and the 140 → 85 column count (cells 3, 14), the
pickle of the model (cell 18), the confusion matrix and F1 on the author's 10 % (cell
19), the submission file (cell 20); the commented-out grid search of cell 17 never runs.

Behaviour on today's libraries (20.10/7), the same as the E71 check gives the original:
LightGBM 4.7 instead of the 2018 one; pandas 3 reads edjefe/edjefa as its string type,
and np.select of cell 5 takes them as it took object columns.

Evaluation: the competition's holdout is a fifth of the households, whole (20.10/9);
macro F1 and predictions on its heads of household, as the competition scores them.
The author predicts every person of the test part; a head's prediction depends on its
own row only, so scoring the heads alone changes nothing.
"""

import os
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "kuriyaman1002/reduce-features-140-85-keeping-f1-score"
COMPETITION = "costa-rican-household-poverty-prediction"
TASK = "ordinal"
TARGET = "Target"
GROUP = "idhogar"
METRIC = "macro_f1"
MSS_COLUMNS = ("meaneduc", "SQBmeaned", "SQBdependency")  # 20.10/4, group key excluded
SPLIT_SEED = kaggle.SPLIT_SEED
FIT_SHARE_SEED = 0  # cell 17's train_test_split; the author's procedure, not the model seed

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))

STATUS_NAMES = ['epared', 'etecho', 'eviv', 'instlevel']
NEEDLESS = ['r4t3', 'tamhog', 'tamviv', 'hhsize', 'v18q', 'v14a', 'agesq',
            'mobilephone', 'paredother', 'pisoother', 'abastaguano',
            'energcocinar1', 'techootro', 'sanitario6', 'elimbasu6',
            'estadocivil7', 'parentesco12', 'tipovivi5',
            'lugar1', 'area1', 'female', 'epared1', 'epared2',
            'epared3', 'etecho1', 'etecho2', 'etecho3',
            'eviv1', 'eviv2', 'eviv3', 'instlevel1', 'instlevel2',
            'instlevel3', 'instlevel4', 'instlevel5', 'instlevel6',
            'instlevel7', 'instlevel8', 'instlevel9']


def _data_cleaning(data: pd.DataFrame) -> pd.DataFrame:
    data['dependency'] = np.sqrt(data['SQBdependency'])
    data['rez_esc'] = data['rez_esc'].fillna(0)
    data['v18q1'] = data['v18q1'].fillna(0)
    data['v2a1'] = data['v2a1'].fillna(0)
    conditions = [
        (data['edjefe'] == 'no') & (data['edjefa'] == 'no'),
        (data['edjefe'] == 'yes') & (data['edjefa'] == 'no'),
        (data['edjefe'] == 'no') & (data['edjefa'] == 'yes'),
        (data['edjefe'] != 'no') & (data['edjefe'] != 'yes') & (data['edjefa'] == 'no'),
        (data['edjefe'] == 'no') & (data['edjefa'] != 'no'),
    ]
    choices = [0, 1, 1, data['edjefe'], data['edjefa']]
    data['edjefx'] = np.select(conditions, choices)
    data['edjefx'] = data['edjefx'].astype(int)
    data.drop(['edjefe', 'edjefa'], axis=1, inplace=True)
    meaneduc_nan = data[data['meaneduc'].isnull()][['Id', 'idhogar', 'escolari']]
    me = meaneduc_nan.groupby('idhogar')['escolari'].mean().reset_index()
    for row in meaneduc_nan.iterrows():
        idx = row[0]
        idhogar = row[1]['idhogar']
        m = me[me['idhogar'] == idhogar]['escolari'].tolist()[0]
        data.at[idx, 'meaneduc'] = m
        data.at[idx, 'SQBmeaned'] = m * m
    return data


def _get_numeric(data: pd.DataFrame, status_name: str) -> pd.DataFrame:
    status_cols = [s for s in data.columns.tolist() if status_name in s]
    status_df = data[status_cols]
    status_df.columns = list(range(status_df.shape[1]))
    status_numeric = status_df.idxmax(1)
    status_numeric.name = status_name
    return pd.concat([data, status_numeric], axis=1)


class AuthorFeatures(BaseEstimator, TransformerMixin):
    """Cells 5–16 on one part: row- and household-local, nothing to fit."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorFeatures":
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        data = _data_cleaning(X.copy())
        data = data.drop('parentesco1', axis=1)
        for status_name in STATUS_NAMES:
            data = _get_numeric(data, status_name)
        sqb_cols = [s for s in data.columns.tolist() if 'SQB' in s]
        parentesco_cols = [s for s in data.columns.tolist() if 'parentesco' in s]
        data = data.drop(NEEDLESS + sqb_cols + parentesco_cols, axis=1)
        return data.drop(['Id', 'idhogar'], axis=1)


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    model = lgb.LGBMClassifier(boosting_type='dart', objective='multiclassova',
                               class_weight='balanced', random_state=0, n_jobs=N_JOBS,
                               verbose=-1)
    return Pipeline([("features", AuthorFeatures()), ("model", model)])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed, group=GROUP)
    train, held = frame.loc[~test], frame.loc[test]
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    prepare, model = pipeline[:-1], pipeline.steps[-1][1]
    heads_fit = (train['parentesco1'] == 1).to_numpy()
    heads_held = (held['parentesco1'] == 1).to_numpy()
    fit_rows = prepare.fit_transform(train.drop(columns=[TARGET]))[heads_fit]
    held_rows = prepare.transform(held.drop(columns=[TARGET]))[heads_held]
    X_fit, _, y_fit, _ = train_test_split(fit_rows, train[TARGET].to_numpy()[heads_fit],
                                          test_size=0.1, random_state=FIT_SHARE_SEED)
    model.fit(X_fit, y_fit)
    predicted = model.predict(held_rows)
    metric = f1_score(held[TARGET].to_numpy()[heads_held], predicted, average='macro')
    return RunResult(float(metric), held.index[heads_held].to_numpy(), predicted)
