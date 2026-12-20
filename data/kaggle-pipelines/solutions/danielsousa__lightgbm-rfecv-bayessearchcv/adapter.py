"""CES adapter: Kaggle kernel danielsousa/lightgbm-rfecv-bayessearchcv (E70 rules, 01.11.2026).

costa-rican-household-poverty-prediction: the poverty level of a household, scored on
heads of household. The notebook's LightGBM model re-expressed as a scikit-learn
Pipeline; the notebook is not executed. Cell numbers are those of the .ipynb.

  labels   — cell 11 (correct_targets): in a household whose members carry different
             targets, every member gets the head's target. Training labels only, done in
             `run` on the training part; the holdout is scored on heads, whose targets it
             never changes.
  treat    — the author's corrections, applied to whatever rows are given, as cells 79–81
             apply them to the test table and cells 17–58 to train:
             dependency recomputed as (hogar_nin + hogar_mayor) / (hogar_adul −
             hogar_mayor), infinities filled with the largest finite value of the same
             rows (cells 17–28); edjefe and edjefa 'no' → 0, 'yes' → 1, as floats
             (cells 32–36); v2a1 set to 0 where (v2a1 is NaN and tipovivi1 == 1) or
             tipovivi4 == 1 or tipovivi5 == 1 — the author's operator precedence, kept
             (cells 42–44); v18q1 0 where v18q == 0 and it is NaN (cells 48–49);
             rez_esc, meaneduc, SQBmeaned NaN → 0 (cells 53–58).
  select   — the 31 columns of cell 72, in its order (Id, idhogar and the zero-std
             columns of cell 60 are dropped there too, and none of them is in the list).
  model    — LGBMClassifier of cell 72 (gbdt, multiclass, class_weight balanced,
             colsample_bytree 0.364, learning_rate 0.117, max_bin 75490, max_depth 312,
             min_child_samples 21, min_child_weight 7, 5392 trees, 249 leaves, reg_alpha
             2.5e-5, reg_lambda 10.9, scale_pos_weight 0.0248, subsample 0.195 every
             3 iterations, subsample_for_bin 126252), fitted on every person of the
             training part without early stopping (cell 85), predicting labels 1–4.

The author leaves random_state=None; here it is the model seed (user decision 01.11/a),
and the E71 original gets 0 and 1 for its two runs (original-env/patches.md).

Not carried over: printing and EDA cells (5, 8, 13, 15, 20–25, 31, 33, 38, 41, 46, 51,
61, 78, 80, 82); the Bayesian search, RFECV and their routine (cells 65–70), which are
string literals the author never ran on Kaggle — their outcome is the constants of
cell 72; the author's check on a random 80/20 split of persons (cells 74–76), which only
prints a score; the submission file (cell 87).

Behaviour on today's libraries (20.10/7): strings are object columns, as pandas read
them in 2018 (the author picks edjefe/edjefa by `dtypes == object`); LightGBM 4 has no
`silent` and passes it on as an unknown parameter, ignored.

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

NAME = "danielsousa/lightgbm-rfecv-bayessearchcv"
COMPETITION = "costa-rican-household-poverty-prediction"
TASK = "ordinal"
TARGET = "Target"
GROUP = "idhogar"
METRIC = "macro_f1"
MSS_COLUMNS = ("meaneduc", "SQBmeaned", "SQBdependency")  # 20.10/4, group key excluded
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))

FEATURES = ['v2a1', 'rooms', 'r4h2', 'r4h3', 'r4m2', 'r4m3', 'r4t1', 'r4t2', 'r4t3', 'tamhog', 'tamviv',
            'escolari', 'energcocinar3', 'hogar_nin', 'hogar_adul', 'dependency', 'edjefe', 'edjefa',
            'meaneduc', 'bedrooms', 'overcrowding', 'qmobilephone', 'lugar1', 'age', 'SQBescolari', 'SQBage',
            'SQBedjefe', 'SQBovercrowding', 'SQBdependency', 'SQBmeaned', 'agesq']
LGB_PARAMS: dict[str, Any] = dict(
    boosting_type='gbdt', class_weight='balanced', colsample_bytree=0.364429092365,
    learning_rate=0.11718910536, max_bin=75490, max_depth=312, min_child_samples=21,
    min_child_weight=7.0, min_split_gain=0.0, n_estimators=5392, num_leaves=249,
    objective='multiclass', reg_alpha=2.51960359296e-05, reg_lambda=10.9020792516,
    scale_pos_weight=0.0247756521295, silent=True, subsample=0.195224406679,
    subsample_for_bin=126252, subsample_freq=3,
)


def correct_targets(frame: pd.DataFrame) -> pd.Series:
    target = frame[TARGET].copy()
    equal = frame.groupby('idhogar')[TARGET].apply(lambda x: x.nunique() == 1)
    for household in equal[~equal].index:
        head = (frame['idhogar'] == household) & (frame['parentesco1'] == 1.0)
        target[frame['idhogar'] == household] = int(frame.loc[head, TARGET].iloc[0])
    return target


class AuthorTreatment(BaseEstimator, TransformerMixin):
    """Cells 17–58 (train) and 79–81 (test): each part corrected from its own rows."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorTreatment":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.astype({c: object for c in X.columns if pd.api.types.is_string_dtype(X[c])})
        dependency = (df['hogar_nin'] + df['hogar_mayor']) * 1.0 / (df['hogar_adul'] - df['hogar_mayor'])
        dependency = dependency.replace([np.inf, -np.inf], np.nan)
        df['dependency'] = dependency.fillna(dependency.nlargest().iloc[0]).values
        for column in ('edjefe', 'edjefa'):
            df[column] = df[column].replace({'no': 0, 'yes': 1}).astype(float)
        rent = ((df['v2a1'].isna() & (df['tipovivi1'] == 1)) | (df['tipovivi4'] == 1)
                | (df['tipovivi5'] == 1))
        df.loc[rent, 'v2a1'] = 0
        df.loc[(df['v18q'] == 0) & df['v18q1'].isna(), 'v18q1'] = 0
        for column in ('rez_esc', 'meaneduc', 'SQBmeaned'):
            df[column] = df[column].fillna(0)
        return df


class Select(BaseEstimator, TransformerMixin):
    def __init__(self, columns: list[str] | None = None) -> None:
        self.columns = columns

    def fit(self, X: pd.DataFrame, y: Any = None) -> "Select":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return X[list(self.columns or FEATURES)]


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
        ("treat", AuthorTreatment()),
        ("select", Select(list(FEATURES))),
        ("model", lgb.LGBMClassifier(n_jobs=N_JOBS, random_state=0, **LGB_PARAMS)),
    ])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed, group=GROUP)
    train, held = frame.loc[~test], frame.loc[test]
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    pipeline.fit(train.drop(columns=[TARGET]), correct_targets(train).to_numpy())
    heads = (held['parentesco1'] == 1).to_numpy()
    predicted = pipeline.predict(held.drop(columns=[TARGET]))[heads]
    metric = f1_score(held[TARGET].to_numpy()[heads], predicted, average='macro')
    return RunResult(float(metric), held.index[heads].to_numpy(), predicted)
