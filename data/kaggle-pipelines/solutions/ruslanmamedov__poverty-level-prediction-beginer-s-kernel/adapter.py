"""CES adapter: Kaggle kernel ruslanmamedov/poverty-level-prediction-beginer-s-kernel (E70, 03.11.2026).

costa-rican-household-poverty-prediction: the poverty level of a household, scored on
heads of household. The notebook's LightGBM model re-expressed as a scikit-learn
Pipeline; the notebook is not executed. Cell numbers are those of the .ipynb.

  features — the author's table code, kept as written and run over the training part
             and the holdout apart, as the author treats train and test (cells 11–94):
             `dependency`, `edjefa`, `edjefe` yes/no → 1/0 (cells 11, 15, 16); gaps in
             v18q1 and rez_esc → 0, rez_esc capped at 5 (cells 22, 25); rent of owned
             and precarious homes → 0 (cells 28, 31; the precedence `isnull() & x == 1`
             kept); in the training part rent becomes "known" 1 / "unknown" 0 (cell 33
             aliases train_df and writes in place), in the holdout the rest gets the
             holdout's mean (cell 34); remaining gaps → each part's own means (cell 36);
             training rows with outlying values dropped (cells 44, 46); eleven sums of
             indicators (cells 51–54, 57, 69–74); household and individual columns sorted
             into boolean, ordered and continuous by the training part (cells 78, 79);
             the parts stacked with the holdout's target empty, cast (cell 80); a
             featuretools EntitySet of people normalised into households (household
             columns and the target moved up) and deep feature synthesis on households,
             depth 2, default primitives (cells 81, 82); columns naming the target
             dropped (cell 85); households split by whether the target is known
             (cell 86); text columns and columns with any gap dropped in each part
             (cell 88); columns correlated above 0.99 with an earlier one in the
             training part, target included, dropped (cell 91); the parts aligned on
             their shared columns (cell 94). One row per household; the household's
             target is that of its first person.
  model    — 10 % of the training households set aside (train_test_split,
             random_state 123, cell 97), StandardScaler fitted on the rest (cell 98),
             LGBMClassifier multiclass (learning rate 0.1, 14 leaves, min_child_samples
             95, colsample_bytree 0.93, subsample 0.96, balanced class weights, up to 5000
             trees, cell 102) stopping after 400 rounds on multi_logloss of the 10 %
             (cell 103; the training set is also in eval_set, as the author passes it).
  predict  — every person of a holdout household gets the household's class (cells
             107, 111); a person whose household has no row gets 4 (cell 112).

The author's LightGBM has random_state=None; here it takes the model seed (decision
01.11 a). Not carried over: EDA, plots and printed correlations (cells 2, 6–10, 12–14,
17–24, 26–27, 29–30, 32, 35, 37–43, 45, 47–50, 55–56, 58–66, 75), the featuretools
install (77), the commented-out H2O AutoML (100, 101), the validation F1 and
confusion matrix (104, 105), feature importance (109) and the submission file
(113–116).

Behaviour on today's libraries (20.10/7), the same as the E71 check gives the original:
pandas 2 (featuretools 1.31 and woodwork 0.31 predate pandas 3), whose chained in-place
writes of cells 33 and 34 still reach the frame, as in the author's pandas; correlations and means
over numeric columns only, as the old pandas silently did; featuretools 1.x names
(add_dataframe, normalize_dataframe, target_dataframe_name) and one process instead of
a dask cluster; the household key comes out of featuretools as a pandas string column,
dropped with the object columns of cell 88.

Evaluation: the competition's holdout is a fifth of the households, whole (20.10/9);
macro F1 and predictions on its heads of household, as the competition scores them.
"""

import os
import warnings
from pathlib import Path
from typing import Any

import featuretools as ft
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "ruslanmamedov/poverty-level-prediction-beginer-s-kernel"
COMPETITION = "costa-rican-household-poverty-prediction"
TASK = "ordinal"
TARGET = "Target"
GROUP = "idhogar"
METRIC = "macro_f1"
MSS_COLUMNS = ("meaneduc", "SQBmeaned", "SQBdependency")  # 20.10/4, group key excluded
MODEL_PARAMS = ("num_leaves", "min_child_samples")
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))

# Cells 51–54, 57, 69–74, terms in the author's order; etecho3*(3) of cell 72 as three terms.
SUMS = {
    'v18q+etecho3': ['v18q', 'etecho3'],
    'v18q+paredblolad': ['v18q', 'paredblolad'],
    'v18q+pisomoscer': ['v18q', 'pisomoscer'],
    'pisomoscer+instlevel8': ['pisomoscer', 'instlevel8'],
    'edjefe+escolari': ['edjefe', 'escolari'],
    'Poor_materials': ['pareddes', 'paredfibras', 'pisonatur', 'pisonotiene', 'techocane', 'epared1',
                       'etecho1', 'eviv1'],
    'Rich_Materials': ['paredblolad', 'pisomoscer', 'techoentrepiso', 'techootro', 'cielorazo', 'epared3',
                       'etecho3', 'eviv3'],
    'Poor_Infrastructure': ['abastaguano', 'noelec', 'epared1', 'etecho1', 'eviv1', 'lugar3', 'sanitario1',
                            'energcocinar1', 'elimbasu3'],
    'Good_Infrastructure': ['sanitario2', 'energcocinar2', 'elimbasu1', 'abastaguadentro', 'planpri',
                            'epared3', 'etecho3', 'etecho3', 'etecho3', 'eviv3', 'lugar1', 'lugar2', 'lugar6'],
    'overcrowding_total': ['hacdor', 'r4t1', 'instlevel1', 'area2'],
    'escolari+hacapo': ['escolari', 'hacapo'],
}


def _clean(df: pd.DataFrame) -> pd.DataFrame:
    """Cells 11–31: text to numbers and the gaps both parts fill alike."""
    for column in ['dependency', 'edjefa', 'edjefe']:
        df[column] = df[column].replace(('yes', 'no'), (1, 0)).astype(float)
    df['v18q1'] = df['v18q1'].fillna(0)
    df['rez_esc'] = df['rez_esc'].fillna(0)
    df.loc[df['rez_esc'] > 5, 'rez_esc'] = 5
    df.loc[(df['v2a1'].isnull() & df['tipovivi1'] == 1), 'v2a1'] = 0
    df.loc[(df['v2a1'].isnull() & df['tipovivi4'] == 1), 'v2a1'] = 0
    return df


def _sums(df: pd.DataFrame) -> pd.DataFrame:
    for name, terms in SUMS.items():
        total = df[terms[0]]
        for term in terms[1:]:
            total = total + df[term]
        df[name] = total
    return df


def _column_kinds(train_df: pd.DataFrame) -> tuple[list[str], ...]:
    """Cells 78–79: household and individual columns by kind, judged on the training part."""
    hh_bool: list[str] = []
    hh_ordered: list[str] = []
    hh_cont: list[str] = []
    ind_bool: list[str] = []
    ind_ordered: list[str] = []
    ind_cont: list[str] = []
    train_list_hh = (list(train_df.drop(['escolari', 'rez_esc'], axis=1).loc[:, 'v2a1':'eviv3'].columns)
                     + list(train_df.loc[:, 'idhogar':'meaneduc'].columns)
                     + list(train_df.drop(['age', 'SQBescolari', 'SQBage', 'agesq', 'Target'], axis=1)
                            .loc[:, 'bedrooms':].columns))
    train_list_ind = [column for column in list(train_df.columns) if column not in set(train_list_hh)]
    for i in train_list_hh:
        if len(train_df[i].unique()) <= 2:
            hh_bool.append(i)
        elif train_df[i].dtypes == 'int':
            hh_ordered.append(i)
        elif train_df[i].dtypes == 'float':
            hh_cont.append(i)
    for i in train_list_ind:
        if len(train_df[i].unique()) == 2:
            ind_bool.append(i)
        elif train_df[i].dtypes == 'int':
            ind_ordered.append(i)
        elif train_df[i].dtypes == 'float':
            ind_cont.append(i)
    return hh_bool, hh_ordered, hh_cont, ind_bool, ind_ordered, ind_cont


def _households(data: pd.DataFrame, household_columns: list[str]) -> pd.DataFrame:
    """Cells 81–85: deep feature synthesis on households, target-named columns dropped."""
    es = ft.EntitySet(id='households')
    es.add_dataframe(dataframe_name='data', dataframe=data, index='Id')
    es.normalize_dataframe(base_dataframe_name='data', new_dataframe_name='household', index='idhogar',
                           additional_columns=household_columns)
    feature_matrix, _ = ft.dfs(entityset=es, target_dataframe_name='household', max_depth=2,
                               verbose=False, n_jobs=1, chunk_size=100)
    return feature_matrix[[x for x in feature_matrix if x == 'Target' or 'Target' not in x]]


class AuthorFeatures(BaseEstimator, TransformerMixin):
    """Cells 11–94 over every row; the training part is the rows whose target is known."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorFeatures":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        known = X[TARGET].notna()
        train_df = X[known].reset_index(drop=True)
        train_df[TARGET] = train_df[TARGET].astype('int64')
        test_df = X[~known].drop(columns=[TARGET]).reset_index(drop=True)
        train_df, test_df = _clean(train_df), _clean(test_df)
        # Cell 33 writes rent through an alias of train_df; the holdout keeps its amounts (cell 34).
        train_df['v2a1'] = train_df['v2a1'].where(train_df['v2a1'].isnull(), 1).fillna(0)
        test_df['v2a1'] = test_df['v2a1'].fillna(test_df['v2a1'].mean())
        train_df = train_df.fillna(train_df.mean(numeric_only=True))
        test_df = test_df.fillna(test_df.mean(numeric_only=True))
        to_drop = train_df.loc[(train_df['rooms'] > 9) | (train_df['r4m1'] > 3) |
                               (train_df['r4t1'] > 5) | (train_df['hogar_nin'] > 6) |
                               (train_df['meaneduc'] > 25) |
                               (train_df['qmobilephone'] > 8) | (train_df['r4h1'] > 2) |
                               (train_df['SQBedjefe'] > 300) | (train_df['SQBescolari'] > 300) |
                               (train_df['SQBhogar_nin'] > 70) | (train_df['SQBovercrowding'] > 25) |
                               (train_df['SQBmeaned'] > 900)].index
        train_df = _sums(train_df.drop(to_drop))
        test_df = _sums(test_df)
        hh_bool, hh_ordered, hh_cont, ind_bool, ind_ordered, ind_cont = _column_kinds(train_df)

        test_df['Target'] = np.nan
        data = pd.concat([train_df, test_df], sort=True)
        for variable in (hh_bool + ind_bool):
            data[variable] = data[variable].astype('bool')
        for variable in (hh_cont + ind_cont):
            data[variable] = data[variable].astype(float)
        for variable in (hh_ordered + ind_ordered):
            try:
                data[variable] = data[variable].astype(int)
            except Exception:  # the author's guard: the target has gaps in the holdout
                pass
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            feature_matrix = _households(data, hh_bool + hh_ordered + hh_cont + ["Target"])

        train_hh = feature_matrix[feature_matrix['Target'].notnull()].reset_index()
        test_hh = feature_matrix[feature_matrix['Target'].isnull()].reset_index()
        train_ids, test_ids = train_hh['idhogar'], test_hh['idhogar']
        train_hh = train_hh.select_dtypes(exclude=['object', 'string']).dropna(axis='columns')
        test_hh = test_hh.select_dtypes(exclude=['object', 'string']).dropna(axis='columns')
        corr_matrix = train_hh.corr(numeric_only=True)
        upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
        train_hh = train_hh.drop(columns=[column for column in upper.columns if any(abs(upper[column]) > 0.99)])
        target = train_hh['Target']
        train_hh, test_hh = train_hh.align(test_hh, join='inner', axis=1)
        return pd.concat([
            train_hh.assign(**{TARGET: target.to_numpy(dtype=float), GROUP: train_ids.to_numpy()}),
            test_hh.assign(**{TARGET: np.nan, GROUP: test_ids.to_numpy()}),
        ], ignore_index=True)


class StoppedLightGBM(ClassifierMixin, BaseEstimator):
    """Cells 96–103: a 10 % stopping split, scaling fitted on the rest, LightGBM."""

    def __init__(self, num_leaves: int = 14, min_child_samples: int = 95, colsample_bytree: float = 0.93,
                 subsample: float = 0.96, learning_rate: float = 0.1, n_estimators: int = 5000,
                 stopping_rounds: int = 400, valid_size: float = 0.1, valid_seed: int = 123,
                 random_state: int = 0) -> None:
        self.num_leaves = num_leaves
        self.min_child_samples = min_child_samples
        self.colsample_bytree = colsample_bytree
        self.subsample = subsample
        self.learning_rate = learning_rate
        self.n_estimators = n_estimators
        self.stopping_rounds = stopping_rounds
        self.valid_size = valid_size
        self.valid_seed = valid_seed
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y: Any) -> "StoppedLightGBM":
        y_all = np.asarray(y).astype(int).reshape(-1, 1)
        X_train, X_test, y_train, y_test = train_test_split(
            X.values, y_all, test_size=self.valid_size, random_state=self.valid_seed)
        self.scaler_ = StandardScaler()
        X_train = self.scaler_.fit_transform(X_train)
        X_test = self.scaler_.transform(X_test)
        self.model_ = lgb.LGBMClassifier(
            max_depth=-1, learning_rate=self.learning_rate, objective='multiclass',
            random_state=self.random_state, verbose=-1, metric='None', n_jobs=N_JOBS,
            n_estimators=self.n_estimators, class_weight='balanced', colsample_bytree=self.colsample_bytree,
            min_child_samples=self.min_child_samples, num_leaves=self.num_leaves, subsample=self.subsample)
        self.model_.fit(X_train, y_train, eval_metric="multiclass", eval_set=[(X_train, y_train), (X_test, y_test)],
                        callbacks=[lgb.early_stopping(self.stopping_rounds, verbose=False)])
        self.classes_ = self.model_.classes_
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.model_.predict(self.scaler_.transform(X.values)).astype(int)


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    return Pipeline([("features", AuthorFeatures()), ("model", StoppedLightGBM())])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed, group=GROUP)
    train, held = frame.loc[~test], frame.loc[test]
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    prepare, model = pipeline[:-1], pipeline.steps[-1][1]
    # The author's stacked table carries the target, empty for the holdout (cell 80).
    households = prepare.fit_transform(pd.concat([train, held.assign(**{TARGET: np.nan})]))
    known = households[TARGET].notna()
    model.fit(households[known].drop(columns=[TARGET, GROUP]), households.loc[known, TARGET])
    unknown = households[~known]
    by_household = pd.Series(model.predict(unknown.drop(columns=[TARGET, GROUP])),
                             index=unknown[GROUP].to_numpy())
    heads = (held['parentesco1'] == 1).to_numpy()
    predicted = held.loc[heads, GROUP].map(by_household).fillna(4).astype(int).to_numpy()
    metric = f1_score(held[TARGET].to_numpy()[heads], predicted, average='macro')
    return RunResult(float(metric), held.index[heads].to_numpy(), predicted)
