"""CES adapter: Kaggle kernel captcalculator/exploration-and-modeling-first-pass (E70).

costa-rican-household-poverty-prediction: the poverty level of a household, scored on
heads of household. The notebook's LightGBM grid search re-expressed as a scikit-learn
Pipeline; the notebook is not executed. Cell numbers are those of the .ipynb in original/.

  features — the author's feature code, kept as written (cells 1, 22–29): Id as the
             index (cell 1); rez_esc 99 set to 5 in the test table only (cell 22, so
             only on the holdout, in `transform`); edjefe, edjefa and dependency with
             both 'yes' and 'no' replaced by 1, then float (cell 23, the author's 'no'
             → 1 kept); rent 0 where the household owns its home (cell 24); household
             sums of escolari, rez_esc, age and estadocivil1 joined back as *_hh
             (cell 25, each part grouped on its own; households are whole in one part);
             ten ratio, sum and difference features (cell 26); every gap and ±inf → -1
             (cell 28); every column but SQB*, idhogar, agesq and Target (cell 29).
  model    — GridSearchCV of LGBMClassifier(class_weight='balanced') over learning_rate
             {0.01, 0.1}, max_depth {3, 4, 5, 6}, n_estimators {500, 1000} and
             colsample_bytree {0.5, 1}, 3 unshuffled stratified folds, macro F1, n_jobs 2
             (cells 34, 37, 38); the refitted best model predicts (cell 40) — the
             submission sub_lgbm1.csv (cell 42). Fitted on every person of the training
             part, as the author fits every person of train.

Not carried over: EDA and plots (cells 2–20, 41), the GradientBoostingClassifier fitted
only for the importance plot (cells 31–32), the logistic regression grid (cells 35–36)
whose submission write is commented out (cell 42), printed scores (cells 36, 39).

Seeds: the author leaves LightGBM unseeded, so it runs on the library's default seeds;
run seed s offsets each of them (data_random_seed 1+s, feature_fraction_seed 2+s,
bagging_seed 3+s, drop_seed 4+s, objective_seed 5+s, extra_seed 6+s): seed 0 is the
author's run. The folds are unshuffled, so they carry no seed.

Threads: GridSearchCV keeps the author's n_jobs 2; each LightGBM runs on one thread, the
same cap the E71 original carries (on two threads per fit the small folds spent more
system time spinning than computing: 153 s against 42 s on a 2000-row slice).

Evaluation: the competition's holdout is a fifth of the households, whole (20.10/9);
macro F1 and predictions on its heads of household, as the competition scores them.
"""

from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.metrics import f1_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "captcalculator/exploration-and-modeling-first-pass"
COMPETITION = "costa-rican-household-poverty-prediction"
TASK = "ordinal"
TARGET = "Target"
GROUP = "idhogar"
METRIC = "macro_f1"
MSS_COLUMNS = ("meaneduc", "SQBmeaned", "SQBdependency")  # 20.10/4, group key excluded
SPLIT_SEED = kaggle.SPLIT_SEED

LGB_THREADS = 1
LGB_SEEDS = {"data_random_seed": 1, "feature_fraction_seed": 2, "bagging_seed": 3,
             "drop_seed": 4, "objective_seed": 5, "extra_seed": 6}

RELABEL_COLS = ['edjefe', 'edjefa', 'dependency']
AGG_DICT = {'escolari': np.sum, 'rez_esc': np.sum, 'age': np.sum, 'estadocivil1': np.sum}
PARAMS = {
    'learning_rate': [0.01, 0.1],
    'max_depth': [3, 4, 5, 6],
    'n_estimators': [500, 1000],
    'colsample_bytree': [0.5, 1],
}


def _author_features(df: pd.DataFrame, test: bool) -> pd.DataFrame:
    df = df.set_index('Id')
    if test:
        df.loc[df['rez_esc'] == 99.0, 'rez_esc'] = 5
    df[RELABEL_COLS] = df[RELABEL_COLS].replace({'yes': 1, 'no': 1}).astype(float)
    df.loc[df.tipovivi1 == 1, 'v2a1'] = 0
    by_hh = df.groupby('idhogar').agg(AGG_DICT)
    df = df.join(by_hh, on='idhogar', rsuffix='_hh')
    df['rent_per_cap'] = df['v2a1'] / df['tamhog']
    df['tab_per_cap'] = df['v18q'] / df['tamhog']
    df['mf_rat'] = df['r4h3'] / df['r4m3']
    df['walls_roof_bad'] = df['epared1'] + df['eviv1']
    df['child_perc'] = (df['r4h1'] + df['r4m1']) / df['r4t3']
    df['young_perc'] = df['r4t1'] / df['hogar_nin']
    df['child_per_adult'] = df['hogar_nin'] / df['hogar_adul']
    df['older_perc'] = df['hogar_mayor'] / df['tamviv']
    df['tamdiff'] = df['tamhog'] - df['tamviv']
    df['comp_tv'] = df['computer'] + df['television']
    df = df.fillna(-1)
    df = df.replace([np.inf, -np.inf], -1)
    keep_cols = [col for col in df.columns if col[:3] != 'SQB']
    keep_cols = [col for col in keep_cols if col not in ['idhogar', 'agesq', 'Target']]
    return df.loc[:, keep_cols]


class AuthorFeatures(BaseEstimator, TransformerMixin):
    """Cells 1, 22–29; the training path in fit_transform, the test path (cell 22) in transform."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorFeatures":
        return self

    def fit_transform(self, X: pd.DataFrame, y: Any = None, **fit_params: Any) -> pd.DataFrame:
        return _author_features(X, test=False)

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return _author_features(X, test=True)


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    lgb_mod = lgb.LGBMClassifier(class_weight='balanced', n_jobs=LGB_THREADS, **LGB_SEEDS)
    grid = GridSearchCV(estimator=lgb_mod, cv=StratifiedKFold(n_splits=3), param_grid=PARAMS,
                        scoring='f1_macro', verbose=1, n_jobs=2)
    return Pipeline([("features", AuthorFeatures()), ("model", grid)])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed, group=GROUP)
    train, held = frame.loc[~test], frame.loc[test]
    pipeline = pipeline.set_params(
        **{f"model__estimator__{k}": v + model_seed for k, v in LGB_SEEDS.items()}
    )
    pipeline.fit(train.drop(columns=[TARGET]), train[TARGET].to_numpy())
    heads = (held['parentesco1'] == 1).to_numpy()
    predicted = pipeline.predict(held.drop(columns=[TARGET]))[heads]
    metric = f1_score(held[TARGET].to_numpy()[heads], predicted, average='macro')
    return RunResult(float(metric), held.index[heads].to_numpy(), predicted)
