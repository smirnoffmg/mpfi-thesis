"""CES adapter: Kaggle kernel monigame/nearest-neighbour-linear-features (E70, 01.11.2026).

bnp-paribas-cardif-claims-management: whether a claim can be accelerated. The kernel's
script re-expressed as a scikit-learn Pipeline; the script itself is not executed. Line
numbers are those of nearest-neighbour-linear-features.py.

  prepare — v22 split into four columns v22-1..v22-4, the character codes of the value
            padded on the left with '@' to four characters, gaps '@@@@' (l. 91–98);
            ID and the 18 listed columns (v91, v1, ..., v122) dropped, gaps filled with
            -999 (l. 100–102); text columns coded by pd.factorize on the training rows
            in order of appearance (-999 is a value of its own), test values looked up in
            the training codes, unseen -1; numeric columns rounded to 5 decimals
            (l. 104–111).
  linear  — the author's addNearestNeighbourLinearFeatures (l. 25–81, 113–117): the
            columns shuffled by Python's random seeded with the run's seed; the first 15
            start 15 groups; each further column joins the group whose least-squares fit
            to the target (LinearRegression without intercept) gains most in log loss of
            its in-sample predictions, if any group of fewer than 5 columns gains; each
            group's regression, fitted on the training rows, adds its prediction as a
            column named by the group's sorted column names. A group of one column has
            the name of that column and overwrites it (l. 77), as in the author's frame.
  model   — ExtraTreesClassifier(n_estimators 750, max_features 50, entropy,
            min_samples_split 4, max_depth 35, min_samples_leaf 2), fitted on every
            training row (l. 119–123); its probability of class 1 (l. 124).

The author's seed is rnd = 12 (l. 20) for the shuffle (l. 37–38 reseed with the global
rnd, not self.rnd) and the forest; here both take the run's model seed.
Behaviour on today's libraries (20.10/7): text is read as object, as pandas read it in
2016 (the dtype == 'O' test of l. 105 and fillna(-999) on text need it); LinearRegression
has lost normalize, which scikit-learn 0.17 ignored without an intercept; today's log_loss
refuses scores outside [0, 1], so the score is scikit-learn 0.17's log_loss (clip to
[1e-15, 1 - 1e-15], rows renormalised, mean), the version of the kernel's time.
Threads: CES_N_JOBS (the author's n_jobs=-1; results do not depend on it).

The new columns are least-squares fits to the target on the very rows the forest is then
trained on (in-sample, no folds); the holdout gets them from regressions that never saw
its labels, as the author's test set did.

Not carried over: the listing of ../input (l. 13), the submission file and its histogram
(l. 126–130).

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
ROC AUC, predictions are labels at the training part's class share (20.10/5).
"""

import os
import random
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn import linear_model
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelBinarizer

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "monigame/nearest-neighbour-linear-features"
COMPETITION = "bnp-paribas-cardif-claims-management"
TASK = "binary"
TARGET = "target"
METRIC = "roc_auc"
MSS_COLUMNS = ("v22", "v50", "v56")  # 20.10/4
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))
DROP_LIST = ['v91', 'v1', 'v8', 'v10', 'v15', 'v17', 'v25', 'v29', 'v34', 'v41', 'v46', 'v54', 'v64', 'v67',
             'v97', 'v105', 'v111', 'v122']


def log_loss_2016(y: Any, y_pred: Any, eps: float = 1e-15) -> float:
    """scikit-learn 0.17 log_loss for a binary target and one column of scores."""
    T = LabelBinarizer().fit_transform(y)
    T = np.append(1 - T, T, axis=1)
    Y = np.clip(y_pred, eps, 1 - eps)[:, np.newaxis]
    Y = np.append(1 - Y, Y, axis=1)
    Y /= Y.sum(axis=1)[:, np.newaxis]
    return float(np.average(-(T * np.log(Y)).sum(axis=1)))


def _v22_chars(v22: pd.Series, i: int) -> pd.Series:
    return v22.fillna('@@@@').apply(lambda x: '@' * (4 - len(str(x))) + str(x)).apply(lambda x: ord(x[i]))


class AuthorPrepare(BaseEstimator, TransformerMixin):
    def _base(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.astype({c: object for c in X.columns if pd.api.types.is_string_dtype(X[c])})
        for i in range(4):
            X[f'v22-{i + 1}'] = _v22_chars(X['v22'], i)
        return X.drop(columns=['ID'] + DROP_LIST).fillna(-999)

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorPrepare":
        train = self._base(X)
        self.codes_ = {c: pd.factorize(train[c])[1] for c in train.columns if train[c].dtype == 'O'}
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = self._base(X)
        for c in out.columns:
            if c in self.codes_:
                out[c] = self.codes_[c].get_indexer(out[c])
            else:
                out[c] = out[c].round(5)
        return out


def _regression() -> linear_model.LinearRegression:
    return linear_model.LinearRegression(fit_intercept=False, copy_X=True)


class NearestNeighbourLinearFeatures(BaseEstimator, TransformerMixin):
    """The author's addNearestNeighbourLinearFeatures (l. 25–81)."""

    def __init__(self, n_neighbours: int = 15, max_elts: int = 5, random_state: int = 0) -> None:
        self.n_neighbours = n_neighbours
        self.max_elts = max_elts
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y: Any) -> "NearestNeighbourLinearFeatures":
        y = np.asarray(y)
        n = self.n_neighbours
        list_vars = list(X.columns)
        random.Random(self.random_state).shuffle(list_vars)
        lastscores = np.zeros(n) + 1e15
        neighbours = [[elt] for elt in list_vars[:n]]
        for elt in list_vars[n:]:
            scores = []
            for indice, elt2 in enumerate(neighbours):
                if len(elt2) < self.max_elts:
                    clf = _regression().fit(X[elt2 + [elt]], y)
                    scores.append(log_loss_2016(y, clf.predict(X[elt2 + [elt]])))
                else:
                    scores.append(lastscores[indice])
            gains = lastscores - scores
            if gains.max() > 0:
                temp = gains.argmax()
                lastscores[temp] = scores[temp]
                neighbours[temp].append(elt)
        self.neighbours_ = neighbours
        self.clfs_ = [_regression().fit(X[elt], y) for elt in neighbours]
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = X.copy()
        for elt, clf in zip(self.neighbours_, self.clfs_):
            out['_'.join(sorted(elt))] = clf.predict(out[elt])
        return out


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    model = ExtraTreesClassifier(n_estimators=750, max_features=50, criterion='entropy', min_samples_split=4,
                                 max_depth=35, min_samples_leaf=2, n_jobs=N_JOBS)
    return Pipeline([("prepare", AuthorPrepare()), ("linear", NearestNeighbourLinearFeatures()),
                     ("model", model)])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    features = frame.drop(columns=[TARGET])
    pipeline.fit(features.loc[~test], frame.loc[~test, TARGET].to_numpy())
    probabilities = pipeline.predict_proba(features.loc[test])[:, 1]
    metric = roc_auc_score(frame.loc[test, TARGET], probabilities)
    labels = kaggle.labels_at_share(probabilities, float(frame.loc[~test, TARGET].mean()))
    return RunResult(float(metric), frame.index[test].to_numpy(), labels)
