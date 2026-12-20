"""CES adapter: Kaggle kernel tilii7/low-ram-bag-of-apps-sparse (E70, 01.11.2026).

talkingdata-mobile-user-demographics: the 12 gender-age groups of a phone's owner.
The kernel's script re-expressed as a scikit-learn Pipeline; the script itself is not
executed. Line numbers are those of low-ram-bag-of-apps-sparse.py.

  frame    — the bag of app labels of a device, built as the author builds it (l. 22–47):
             the label ids of an app joined by spaces, the labels of the apps of an event
             joined, the events of a device joined; an app without labels gives "nan" to
             its event, an event without apps "nan" to its device (str of a gap, as
             written). These are the author's data, not fitted to anything, so they are a
             column `app_lab` of the frame; the brand and model come from the frame
             (l. 52–55, 64–72: first row of a device, as check-data joins it), so MSS
             disturbs them (20.10/4).
  features — phone_brand, device_model and app_lab as strings, a device without events
             "nan" (l. 103–104), joined by spaces and counted by CountVectorizer(min_df=1)
             (l. 100, 105). Like the author's train/test concatenation (l. 94–108), it is
             fitted on every row at once: the training part first, the holdout after.
  model    — groups label encoded (l. 112–114); 80 % of the training rows drawn by
             train_test_split (l. 119), the other 20 % only watched, never stopped on;
             xgb.train multi:softprob, 12 classes, gbtree, eta 0.15, 120 rounds
             (l. 125–137); predictions from the first best_iteration rounds (l. 139),
             which without early stopping is 119 of 120 in the author's xgboost
             (0.60 training.py: `best_iteration = nboost - 1`) — kept.

The author's train_test_split has no seed; it is seeded with the model seed (user
decision 01.11 (a)). The author's xgboost has no randomness of its own (no subsampling);
its seed is the model seed too. Behaviour on today's libraries (20.10/7), the same as
the E71 check gives the original: xgboost 3 builds trees by `hist` where the author's
version used `exact` for data of this size; `ntree_limit` is `iteration_range`; the
removed `silent` is not passed. Threads are CES_N_JOBS where the original takes every
core; the E71 check found the same predictions either way.

Not carried over: the watchlist's printed mlogloss (l. 136–137, no effect on the model),
the commented-out hashing and TF-IDF variants (l. 84–102), the submission file
(l. 141–145).

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
mlogloss, predictions are the argmax group. The script prints no metric of its own split
(only the watchlist log), so condition 3 of E70 is checked against a prior-only
DummyClassifier.

Data: the competition's training frame as check-data built it (E65) with `app_lab` from
app_labels, app_events and events, cached as <data_dir>/frame.parquet on first load.
"""

import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import log_loss
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "tilii7/low-ram-bag-of-apps-sparse"
COMPETITION = "talkingdata-mobile-user-demographics"
TASK = "multiclass"
TARGET = "group"
METRIC = "mlogloss"
MSS_COLUMNS = ("device_model", "n_events", "phone_brand")  # 20.10/4
# The booster's settings live inside the wrapper; mpfi moves them by name (PPS).
MODEL_PARAMS = ("eta", "num_boost_round")
SPLIT_SEED = kaggle.SPLIT_SEED
KEY = "device_id"
TEXT = ["phone_brand", "device_model", "app_lab"]

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))


def _joined(x: pd.Series) -> str:
    return " ".join(str(s) for s in x)


def _app_lab(folder: Path, devices: set[int]) -> pd.Series:
    app_lab = pd.read_csv(folder / "app_labels.csv.zip")
    app_lab = app_lab.groupby("app_id")["label_id"].apply(_joined)
    events = pd.read_csv(folder / "events.csv.zip", usecols=["event_id", "device_id"])
    events = events[events[KEY].isin(devices)]
    wanted = set(events["event_id"])
    app_ev = pd.concat(
        chunk[chunk["event_id"].isin(wanted)]
        for chunk in pd.read_csv(folder / "app_events.csv.zip", usecols=["event_id", "app_id"],
                                 chunksize=2_000_000)
    )
    app_ev["app_lab"] = app_ev["app_id"].map(app_lab)
    app_ev = app_ev.groupby("event_id")["app_lab"].apply(_joined)
    events["app_lab"] = events["event_id"].map(app_ev)
    return events.groupby(KEY)["app_lab"].apply(_joined)


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    folder = Path(kaggle.frame_cli.DATA_DIR) / COMPETITION / "data"
    bags = _app_lab(folder, set(frame[KEY]))
    frame["app_lab"] = frame[KEY].map(bags)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


class BagOfApps(BaseEstimator, TransformerMixin):
    """Lines 100–105: brand, model and app labels as one string, counted."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "BagOfApps":
        self.vectorizer_ = CountVectorizer(min_df=1).fit(self._docs(X))
        return self

    def transform(self, X: pd.DataFrame) -> Any:
        return self.vectorizer_.transform(self._docs(X))

    def fit_transform(self, X: pd.DataFrame, y: Any = None, **fit_params: Any) -> Any:
        self.vectorizer_ = CountVectorizer(min_df=1)
        return self.vectorizer_.fit_transform(self._docs(X))

    @staticmethod
    def _docs(X: pd.DataFrame) -> pd.Series:
        # astype(np.str) of 2016: str() of every value, a gap becomes "nan".
        text = X[TEXT].astype(object).map(str)
        return text.apply(lambda x: " ".join(s for s in x), axis=1)


class HeldOutXGBoost(ClassifierMixin, BaseEstimator):
    """Lines 112–139: xgb.train on 80 % of the rows it is given, 119 rounds predicted."""

    def __init__(self, eta: float = 0.15, num_boost_round: int = 120,
                 train_size: float = 0.80, random_state: int = 0) -> None:
        self.eta = eta
        self.num_boost_round = num_boost_round
        self.train_size = train_size
        self.random_state = random_state

    def fit(self, X: Any, y: Any) -> "HeldOutXGBoost":
        self.classes_, codes = np.unique(np.asarray(y), return_inverse=True)
        X_train, _, y_train, _ = train_test_split(
            X, codes, train_size=self.train_size, random_state=self.random_state
        )
        params = {"objective": "multi:softprob", "num_class": len(self.classes_),
                  "booster": "gbtree", "eval_metric": "mlogloss", "eta": self.eta,
                  "seed": self.random_state, "nthread": N_JOBS}
        self.booster_ = xgb.train(params, xgb.DMatrix(X_train, y_train), self.num_boost_round)
        return self

    def predict_proba(self, X: Any) -> np.ndarray:
        # xgboost 0.60 set best_iteration to nboost - 1 without early stopping; xgboost 3
        # leaves it undefined, so the 119 rounds are named here.
        return self.booster_.predict(
            xgb.DMatrix(X), iteration_range=(0, self.booster_.num_boosted_rounds() - 1)
        )

    def predict(self, X: Any) -> np.ndarray:
        return self.classes_[self.predict_proba(X).argmax(axis=1)]


def build_pipeline() -> Pipeline:
    return Pipeline([("features", BagOfApps()), ("model", HeldOutXGBoost())])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    train, held = frame.loc[~test], frame.loc[test]
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    prepare, model = pipeline[:-1], pipeline.steps[-1][1]
    features = prepare.fit_transform(pd.concat([train, held]).drop(columns=[TARGET]))
    model.fit(features[: len(train)], train[TARGET])
    probabilities = model.predict_proba(features[len(train):])
    classes = model.classes_
    metric = log_loss(held[TARGET], probabilities, labels=classes)
    return RunResult(
        float(metric), held.index.to_numpy(), classes[probabilities.argmax(axis=1)]
    )
