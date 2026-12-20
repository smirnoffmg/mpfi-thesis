"""CES adapter: Kaggle kernel nikitpatel/random-grid-bayes-search-cv-for-xgb (E70, 05.11.2026).

costa-rican-household-poverty-prediction: the poverty level of a household, scored on
heads of household. The notebook's last submission re-expressed as a scikit-learn
Pipeline; the notebook is not executed. Cell numbers are those of
random-grid-bayes-search-cv-for-xgb.ipynb.

  features — the author's feature code, kept as written, run on the training part and on
             the holdout apart, as the author runs it on train and test apart:
             is_test 0/1 (cell 8), ratio features (cell 12), yes/no of dependency,
             edjefe, edjefa as 0/1 floats and idhogar label encoded (cells 13, 15),
             ratio and difference features, min/max/mean and mean/count over the adults
             of each household, dropped SQB*, agesq, Id, idhogar, hhsize, female, area2
             (cells 16, 18), gaps filled with 0 (cell 20), Id and Target dropped (cell 22).
             A household is never split between the parts (20.10/9), so the household
             aggregates of a part are those of the whole data.
  model    — BayesSearchCV over XGBClassifier (multi:softmax, tree_method approx, one
             thread) with the author's search space, 10 iterations, accuracy on
             StratifiedKFold(3, shuffle, random_state 42), refit on all rows (cells 42–43);
             fitted on every person of the training part, as the author fits on all of
             train (cell 22). The search runs inside fit (02.11 g: a search over a fixed
             model, not AutoML).

The notebook writes three submissions: RandomizedSearchCV (cells 26–31, xgb.csv),
GridSearchCV (cells 34–38, xgb1.csv) and BayesSearchCV (cells 40–47, xgb2.csv). It names
none as chosen, so the last one, xgb2.csv, is carried over (21.10/1). Not carried over:
the two earlier searches and their submissions, the column cleaning of cell 10 (it
changes only df_all, which nothing reads afterwards), the progress callback of cell 42
(prints and a csv of search results), the printouts of cells 21, 23, 45, the submission
file.

Behaviour on today's libraries (20.10/7), the same as the E71 check gives the original:
strings are object columns, as pandas read them in 2018; xgboost 3 takes class labels
0..3 only, so the target is shifted by one before the fit and the predictions back
after it. xgboost 3 ignores silent and scale_pos_weight (a binary-only setting) and
says so; the search still draws scale_pos_weight, so its points are the author's.

Seeds: the search draws its points with the run's seed (author: 42), the booster takes
the run's seed (author: xgboost's default seed 0); the folds keep the author's
random_state 42.

Evaluation: the competition's holdout is a fifth of the households, whole (20.10/9);
macro F1 and predictions on its heads of household, as the competition scores them.
"""

import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder
from skopt import BayesSearchCV
from xgboost import XGBClassifier

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "nikitpatel/random-grid-bayes-search-cv-for-xgb"
COMPETITION = "costa-rican-household-poverty-prediction"
TASK = "ordinal"
TARGET = "Target"
GROUP = "idhogar"
METRIC = "macro_f1"
MSS_COLUMNS = ("meaneduc", "SQBmeaned", "SQBdependency")  # 20.10/4, group key excluded
SPLIT_SEED = kaggle.SPLIT_SEED

# The search runs its three folds side by side (author: n_jobs 3); results do not depend on it.
N_JOBS = min(3, int(os.environ.get("CES_N_JOBS", "1")))

SEARCH_SPACES = {
    'learning_rate': (0.01, 1.0, 'log-uniform'),
    'min_child_weight': (0, 10),
    'max_depth': (0, 50),
    'max_delta_step': (0, 20),
    'subsample': (0.01, 1.0, 'uniform'),
    'colsample_bytree': (0.01, 1.0, 'uniform'),
    'colsample_bylevel': (0.01, 1.0, 'uniform'),
    'reg_lambda': (1e-9, 1000, 'log-uniform'),
    'reg_alpha': (1e-9, 1.0, 'log-uniform'),
    'gamma': (1e-9, 0.5, 'log-uniform'),
    'min_child_weight': (0, 5),  # noqa: F601 — the author's dict repeats the key; the last wins
    'n_estimators': (50, 100),
    'scale_pos_weight': (1e-6, 500, 'log-uniform'),
}


def _extract_features(df: pd.DataFrame) -> None:
    df['bedrooms_to_rooms'] = df['bedrooms']/df['rooms']
    df['rent_to_rooms'] = df['v2a1']/df['rooms']
    df['rent_to_bedrooms'] = df['v2a1']/df['bedrooms']
    df['tamhog_to_rooms'] = df['tamhog']/df['rooms']
    df['tamhog_to_bedrooms'] = df['tamhog']/df['bedrooms']
    df['r4t3_to_tamhog'] = df['r4t3']/df['tamhog']
    df['r4t3_to_rooms'] = df['r4t3']/df['rooms']
    df['r4t3_to_bedrooms'] = df['r4t3']/df['bedrooms']
    df['rent_to_r4t3'] = df['v2a1']/df['r4t3']
    df['v2a1_to_r4t3'] = df['v2a1']/(df['r4t3'] - df['r4t1'])
    df['hhsize_to_rooms'] = df['hhsize']/df['rooms']
    df['hhsize_to_bedrooms'] = df['hhsize']/df['bedrooms']
    df['rent_to_hhsize'] = df['v2a1']/df['hhsize']
    df['qmobilephone_to_r4t3'] = df['qmobilephone']/df['r4t3']
    df['qmobilephone_to_v18q1'] = df['qmobilephone']/df['v18q1']


def _encode_data(df: pd.DataFrame) -> None:
    yes_no_map = {'no': 0, 'yes': 1}
    df['dependency'] = df['dependency'].replace(yes_no_map).astype(np.float32)
    df['edjefe'] = df['edjefe'].replace(yes_no_map).astype(np.float32)
    df['edjefa'] = df['edjefa'].replace(yes_no_map).astype(np.float32)
    df['idhogar'] = LabelEncoder().fit_transform(df['idhogar'])


def _do_features(df: pd.DataFrame) -> pd.DataFrame:
    feats_div = [('children_fraction', 'r4t1', 'r4t3'),
                 ('working_man_fraction', 'r4h2', 'r4t3'),
                 ('all_man_fraction', 'r4h3', 'r4t3'),
                 ('human_density', 'tamviv', 'rooms'),
                 ('human_bed_density', 'tamviv', 'bedrooms'),
                 ('rent_per_person', 'v2a1', 'r4t3'),
                 ('rent_per_room', 'v2a1', 'rooms'),
                 ('mobile_density', 'qmobilephone', 'r4t3'),
                 ('tablet_density', 'v18q1', 'r4t3'),
                 ('mobile_adult_density', 'qmobilephone', 'r4t2'),
                 ('tablet_adult_density', 'v18q1', 'r4t2')]
    feats_sub = [('people_not_living', 'tamhog', 'tamviv'),
                 ('people_weird_stat', 'tamhog', 'r4t3')]
    for f_new, f1, f2 in feats_div:
        df['fe_' + f_new] = (df[f1] / df[f2]).astype(np.float32)
    for f_new, f1, f2 in feats_sub:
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
    df.drop([f_ for f_ in df.columns if f_.startswith('SQB') or f_ == 'agesq'], axis=1, inplace=True)
    df.drop(['Id', 'idhogar'], axis=1, inplace=True)
    df.drop(['hhsize', 'female', 'area2'], axis=1, inplace=True)
    return df


class AuthorFeatures(BaseEstimator, TransformerMixin):
    """Cells 8–22 on the training part and on the holdout apart (`first_part` rows first)."""

    def __init__(self, first_part: int = 0) -> None:
        self.first_part = first_part

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorFeatures":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.astype({c: object for c in X.columns if pd.api.types.is_string_dtype(X[c])})
        cut = self.first_part or len(X)
        parts = [X.iloc[:cut], X.iloc[cut:]] if cut < len(X) else [X]
        out = []
        for is_test, part in enumerate(parts):
            part = part.copy()
            part['is_test'] = is_test
            _extract_features(part)
            _encode_data(part)
            part = _do_features(part)
            out.append(part.fillna(0).drop(['Id', TARGET], axis=1, errors='ignore'))
        return pd.concat(out)


def _search(random_state: int, booster_seed: int | None) -> BayesSearchCV:
    return BayesSearchCV(
        estimator=XGBClassifier(n_jobs=1, objective='multi:softmax', silent=1,
                                tree_method='approx', random_state=booster_seed),
        search_spaces=SEARCH_SPACES,
        scoring='accuracy',
        cv=StratifiedKFold(n_splits=3, shuffle=True, random_state=42),
        n_jobs=N_JOBS,
        n_iter=10,
        verbose=0,
        refit=True,
        random_state=random_state,
    )


class BayesXGB(BaseEstimator):
    """Cells 42–43: BayesSearchCV over XGBClassifier, refitted on every row it is given.

    `booster_seed` -1 gives the booster the run's seed; None leaves xgboost's default
    seed, as in the author's run (the exact-match check of e71.note).
    """

    def __init__(self, random_state: int = 0, booster_seed: int | None = -1) -> None:
        self.random_state = random_state
        self.booster_seed = booster_seed

    def fit(self, X: pd.DataFrame, y: Any) -> "BayesXGB":
        booster = self.random_state if self.booster_seed == -1 else self.booster_seed
        self.search_ = _search(self.random_state, booster)
        self.search_.fit(X, np.asarray(y) - 1)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.search_.predict(X) + 1


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    return Pipeline([("features", AuthorFeatures()), ("model", BayesXGB())])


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
    model.fit(fit_rows, train[TARGET].to_numpy())
    heads = (held['parentesco1'] == 1).to_numpy()
    predicted = model.predict(held_rows[heads])
    metric = f1_score(held[TARGET].to_numpy()[heads], predicted, average='macro')
    return RunResult(float(metric), held.index[heads].to_numpy(), predicted)
