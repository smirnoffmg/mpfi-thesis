"""CES adapter: Kaggle kernel ischurov/more-feature-eng-lgb-5-fold-early-stopping (E70, 01.11.2026).

costa-rican-household-poverty-prediction: the poverty level of a household, scored on
heads of household. The notebook's model re-expressed as a scikit-learn Pipeline; the
notebook is not executed. Cell numbers are those of the .ipynb.

  features — the author's `preprocess` (cell 4), kept as written: one row per household
             (`idhogar`), means of 29 columns, std/min/max of escolari and age, sum of
             dis, rent/room/schooling ratios, head-of-household interactions, a
             "technics" sum, and nine one-hot groups turned into pandas categoricals by
             idxmax over the household means. Stateless; the training part and the
             holdout go through it apart, as the author's train and test (cells 5, 8).
  target   — a household's Target is the mean over its members cast to int (cell 5).
  model    — LGBMClassifier, DART, class_weight balanced, drop_rate 0.9,
             min_data_in_leaf 100, max_bin 255, 500 trees, bagging_fraction 0.01,
             min_sum_hessian_in_leaf 1, importance gain, lr 0.1, 31 leaves (cell 7);
             fitted on each of five StratifiedKFold(shuffle=True) training folds with
             the remaining fold as eval set and early stopping after 20 rounds (cell 10);
             the five fold models' predicted labels are averaged and rounded (cell 11).
  predict  — each head of household of the holdout gets its household's label (cell 12).

The author's fold shuffle is unseeded; here it takes the model seed (decision 01.11 (a)).
LightGBM keeps its own default seeds, as the author left them. On today's libraries
(20.10/7), as the E71 check runs the original: group means and std over numeric columns
only (`numeric_only=True`, which the author's pandas did by dropping text columns);
early stopping as a LightGBM 4 callback. LightGBM does not stop early in DART mode
(it warns and trains all 500 trees), and bagging_fraction without bagging_freq draws no
bags; both as in the original under the same LightGBM.

Not carried over: the feature importance listing (cell 15), the submission file (cell 13).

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

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "ischurov/more-feature-eng-lgb-5-fold-early-stopping"
COMPETITION = "costa-rican-household-poverty-prediction"
TASK = "ordinal"
TARGET = "Target"
GROUP = "idhogar"
METRIC = "macro_f1"
MSS_COLUMNS = ("meaneduc", "SQBmeaned", "SQBdependency")  # 20.10/4, group key excluded
# The LightGBM settings live inside the fold wrapper; mpfi moves them by name (PPS).
MODEL_PARAMS = ("num_leaves", "min_data_in_leaf")
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))

MEAN_COLUMNS = ['escolari', 'age', 'hogar_nin', 'hogar_total', 'epared3', 'epared1',
                'etecho3', 'etecho1', 'eviv3', 'eviv1', 'male',
                'r4h1', 'r4h2', 'r4h3', 'r4m1', 'r4m2', 'r4m3',
                'r4t1', 'r4t2', 'r4t3', 'v2a1', 'rooms', 'bedrooms', 'meaneduc',
                'SQBdependency', 'rez_esc', 'refrig', 'tamviv', 'overcrowding']
PREFIXES = ['lugar', 'area', 'tipovivi', 'energcocinar', 'sanitario', 'pared', 'piso', 'abastagua']
SUBSETS = {'electricity': ['public', 'planpri', 'noelec', 'coopele']}


def _mk_category(dummies: pd.DataFrame) -> pd.Series:
    assert (dummies.sum(axis=1) <= 1).all()
    nans = dummies.sum(axis=1) != 1
    if nans.any():
        dummies = dummies.assign(_na=nans.astype(int))
    return dummies.idxmax(axis=1).astype('category')


def _mk_categoricals(df: pd.DataFrame) -> pd.DataFrame:
    categoricals = pd.DataFrame()
    for prefix in PREFIXES:
        columns = df.columns[df.columns.str.startswith(prefix)]
        categoricals[prefix] = _mk_category(df[columns])
    for feature_name, subset in SUBSETS.items():
        categoricals[feature_name] = _mk_category(df[subset])
    return categoricals


def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    groupper = df.groupby('idhogar')
    means = groupper.mean(numeric_only=True)
    interactions = (pd.DataFrame(dict(
                    head_escolari=df.parentesco1 * df.escolari,
                    head_female=df.parentesco1 * df.female,
                    head_partner_escolari=df.parentesco2 * df.escolari))
                    .groupby(df.idhogar)
                    .max())
    return (means[MEAN_COLUMNS]
            .join(groupper.std(numeric_only=True)[['escolari', 'age']], rsuffix='_std')
            .join(groupper[['escolari', 'age']].min(), rsuffix="_min")
            .join(groupper[['escolari', 'age']].max(), rsuffix="_max")
            .join(groupper[['dis']].sum(), rsuffix="_sum")
            .assign(child_rate=lambda x: x.hogar_nin / x.hogar_total,
                    wrf=lambda x: x.epared3 - x.epared1 + x.etecho3 - x.etecho1 + x.eviv3 - x.eviv1,
                    escolari_range=lambda x: x.escolari_max - x.escolari_min,
                    age_range=lambda x: x.age_max - x.age_min,
                    rent_per_individual=lambda x: x.v2a1 / x.r4t3,
                    rent_per_child=lambda x: x.v2a1 / x.r4t1,
                    rent_per_over65=lambda x: x.v2a1 / x.r4t3,
                    rent_per_room=lambda x: x.v2a1 / x.rooms,
                    rent_per_bedroom=lambda x: x.v2a1 / x.bedrooms,
                    rooms_per_individual=lambda x: x.rooms / x.r4t3,
                    rooms_per_child=lambda x: x.rooms / x.r4t1,
                    bedrooms_per_individual=lambda x: x.bedrooms / x.r4t3,
                    bedrooms_per_child=lambda x: x.bedrooms / x.r4t1,
                    years_schooling_per_individual=lambda x: x.escolari / x.r4t3,
                    years_schooling_per_adult=lambda x: x.escolari / (x.r4t3 - x.r4t1),
                    years_schooling_per_child=lambda x: x.escolari / x.r4t3)
            .drop(['hogar_nin', 'hogar_total', 'epared3', 'epared1',
                   'etecho3', 'etecho1', 'eviv3', 'eviv1'], axis=1)
            .join(interactions)
            .join(groupper[['computer', 'television', 'qmobilephone', 'v18q1']]
                  .mean().sum(axis=1).rename('technics'))
            .assign(technics_per_individual=lambda x: x.technics / x.r4t3,
                    technics_per_child=lambda x: x.technics / x.r4t1)
            .join(_mk_categoricals(means)))


class HouseholdFeatures(BaseEstimator, TransformerMixin):
    """Cell 4: people in, one row per household out (index `idhogar`)."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "HouseholdFeatures":
        self.columns_ = list(X.columns)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return preprocess(X)


class FoldAverage(ClassifierMixin, BaseEstimator):
    """Cells 7, 10, 11: one LightGBM per stratified fold, labels averaged and rounded."""

    def __init__(self, n_splits: int = 5, random_state: int = 0, num_leaves: int = 31,
                 min_data_in_leaf: int = 100) -> None:
        self.n_splits = n_splits
        self.random_state = random_state
        self.num_leaves = num_leaves
        self.min_data_in_leaf = min_data_in_leaf

    def _model(self) -> lgb.LGBMClassifier:
        return lgb.LGBMClassifier(class_weight='balanced', boosting_type='dart',
                                  drop_rate=0.9, min_data_in_leaf=self.min_data_in_leaf,
                                  max_bin=255, n_estimators=500, bagging_fraction=0.01,
                                  min_sum_hessian_in_leaf=1, importance_type='gain',
                                  learning_rate=0.1, max_depth=-1,
                                  num_leaves=self.num_leaves, n_jobs=N_JOBS, verbose=-1)

    def fit(self, X: pd.DataFrame, y: Any) -> "FoldAverage":
        y = pd.Series(np.asarray(y), index=X.index)
        self.classes_ = np.unique(y)
        kf = StratifiedKFold(n_splits=self.n_splits, shuffle=True, random_state=self.random_state)
        self.models_ = []
        for train_index, test_index in kf.split(X, y):
            X_train, X_val = X.iloc[train_index], X.iloc[test_index]
            y_train, y_val = y.iloc[train_index], y.iloc[test_index]
            clf = self._model()
            clf.fit(X_train, y_train, eval_set=[(X_val, y_val)],
                    callbacks=[lgb.early_stopping(20, verbose=False)])
            self.models_.append(clf)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        predicts = [m.predict(X) for m in self.models_]
        return np.array(predicts).mean(axis=0).round().astype(int)


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    return Pipeline([("features", HouseholdFeatures()), ("model", FoldAverage())])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed, group=GROUP)
    train, held = frame.loc[~test], frame.loc[test]
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    prepare, model = pipeline[:-1], pipeline.steps[-1][1]
    X = prepare.fit_transform(train.drop(columns=[TARGET]))
    y = train.groupby(GROUP)[TARGET].mean().astype(int).loc[X.index]
    model.fit(X, y)
    X_held = prepare.transform(held.drop(columns=[TARGET]))
    by_household = pd.Series(model.predict(X_held), index=X_held.index)
    heads = (held['parentesco1'] == 1).to_numpy()
    predicted = by_household.loc[held.loc[heads, GROUP]].to_numpy()
    metric = f1_score(held[TARGET].to_numpy()[heads], predicted, average='macro')
    return RunResult(float(metric), held.index[heads].to_numpy(), predicted)
