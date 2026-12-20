"""CES adapter: Kaggle kernel trottefox/nearest-neighbour-linear-features (E70, 06.11.2026).

bnp-paribas-cardif-claims-management: whether a claim can be accelerated. The kernel's
script re-expressed as a scikit-learn Pipeline; the script itself is not executed. Line
numbers are those of nearest-neighbour-linear-features.py.

  prepare — v22 split into four character codes v22-1..v22-4 (left-padded with '@' to
            four characters, ord of each; gaps as '@@@@'; l. 93–100); ID and the 18
            columns of drop_list dropped, every gap filled with -999 (l. 102–104); text
            columns coded by pd.factorize of the training rows, unseen values -1
            (l. 108–111), numeric ones rounded to 5 decimals (l. 112–114).
  linear  — the author's addNearestNeighbourLinearFeatures (l. 25–85, 116–120): the
            columns shuffled by Python's random seeded with the run's seed, the first 20
            start 20 groups; each further column joins the group whose least-squares fit
            to the target (LinearRegression without intercept) it improves most in log
            loss, groups capped at 3 columns; each group's fit is appended as a column
            named by its sorted members (a one-column group overwrites that column with
            its fit, as in the author's code).
  model   — ExtraTreesClassifier (750 trees, max_features 50, entropy, min_samples_split
            4, max_depth 35, min_samples_leaf 2; l. 122–126), random_state the run's seed;
            the submitted probability of class 1 (l. 126–130).

The author's seed rnd = 12 goes to Python's random (l. 21, 37) and to the forest (l. 123);
here the run's seed goes to both, so seed 12 is the author's run. Today's scikit-learn
has no `normalize` on LinearRegression (removed in 1.2); with fit_intercept=False the old
library ignored it, so it is dropped (20.10/7). Today's log_loss refuses scores outside
[0, 1], which the author's library clipped to [1e-15, 1 - 1e-15]; the clip is written out
(20.10/7). Text columns are object columns, as pandas read them in 2016: under pandas 3 a
text column without gaps stays `str` and would miss the author's dtype == 'O' test
(20.10/7). Not carried over: the `ls ../input`
print (l. 12), the per-group print of fit (l. 72–73) and the histogram (l. 132).

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
ROC AUC, predictions are labels at the training part's class share (20.10/5).
"""

import os
import random
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn import ensemble, linear_model, metrics
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "trottefox/nearest-neighbour-linear-features"
COMPETITION = "bnp-paribas-cardif-claims-management"
TASK = "binary"
TARGET = "target"
METRIC = "roc_auc"
MSS_COLUMNS = ("v22", "v50", "v56")  # 20.10/4
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))
DROP_LIST = ['v91', 'v1', 'v8', 'v10', 'v15', 'v17', 'v25', 'v29', 'v34', 'v41', 'v46', 'v54', 'v64',
             'v67', 'v97', 'v105', 'v111', 'v122']


def _v22_codes(frame: pd.DataFrame) -> pd.DataFrame:
    padded = frame['v22'].fillna('@@@@').apply(lambda x: '@' * (4 - len(str(x))) + str(x))
    for i in range(4):
        frame[f'v22-{i + 1}'] = padded.apply(lambda x, i=i: ord(x[i]))
    return frame


class AuthorPrepare(BaseEstimator, TransformerMixin):
    def _base(self, X: pd.DataFrame) -> pd.DataFrame:
        frame = _v22_codes(X.astype({c: object for c in X.columns if pd.api.types.is_string_dtype(X[c])}))
        return frame.drop(columns=['ID'] + DROP_LIST, errors='ignore').fillna(-999)

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorPrepare":
        train = self._base(X)
        self.refcols_ = list(train.columns)
        self.codes_ = {c: pd.factorize(train[c])[1] for c in self.refcols_ if train[c].dtype == 'O'}
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = self._base(X)
        for elt in self.refcols_:
            if elt in self.codes_:
                out[elt] = self.codes_[elt].get_indexer(out[elt])
            else:
                out[elt] = out[elt].round(5)
        return out


class NearestNeighbourLinearFeatures(BaseEstimator, TransformerMixin):
    def __init__(self, n_neighbours: int = 20, max_elts: int = 3, random_state: int = 0) -> None:
        self.n_neighbours = n_neighbours
        self.max_elts = max_elts
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y: Any) -> "NearestNeighbourLinearFeatures":
        n = self.n_neighbours
        list_vars = list(X.columns)
        random.Random(self.random_state).shuffle(list_vars)
        lastscores = np.zeros(n) + 1e15
        self.neighbours_ = [[elt] for elt in list_vars[:n]]
        for elt in list_vars[n:]:
            scores = []
            for indice, elt2 in enumerate(self.neighbours_):
                if len(elt2) < self.max_elts:
                    clf = linear_model.LinearRegression(fit_intercept=False, copy_X=True, n_jobs=N_JOBS)
                    clf.fit(X[elt2 + [elt]], y)
                    scores.append(metrics.log_loss(y, np.clip(clf.predict(X[elt2 + [elt]]), 1e-15, 1 - 1e-15)))
                else:
                    scores.append(lastscores[indice])
            gains = lastscores - scores
            if gains.max() > 0:
                temp = gains.argmax()
                lastscores[temp] = scores[temp]
                self.neighbours_[temp].append(elt)
        self.clfs_ = [linear_model.LinearRegression(fit_intercept=False, copy_X=True, n_jobs=N_JOBS)
                      .fit(X[elt], y) for elt in self.neighbours_]
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        for elt, clf in zip(self.neighbours_, self.clfs_):
            X['_'.join(pd.Series(elt).sort_values().values)] = clf.predict(X[elt])
        return X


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
        ("prepare", AuthorPrepare()),
        ("linear", NearestNeighbourLinearFeatures()),
        ("model", ensemble.ExtraTreesClassifier(
            n_estimators=750, max_features=50, criterion='entropy', min_samples_split=4,
            max_depth=35, min_samples_leaf=2, n_jobs=N_JOBS)),
    ])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    features = frame.drop(columns=[TARGET])
    pipeline.fit(features.loc[~test], frame.loc[~test, TARGET].to_numpy())
    probabilities = pipeline.predict_proba(features.loc[test])[:, 1]
    metric = metrics.roc_auc_score(frame.loc[test, TARGET], probabilities)
    labels = kaggle.labels_at_share(probabilities, float(frame.loc[~test, TARGET].mean()))
    return RunResult(float(metric), frame.index[test].to_numpy(), labels)

