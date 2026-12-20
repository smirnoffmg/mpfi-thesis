"""CES adapter: Kaggle kernel kylingu/talkingdata-learning (E70, 02.11.2026).

talkingdata-mobile-user-demographics: the 12 gender-age groups of a phone's owner.
The notebook's XGBoost model re-expressed as a scikit-learn Pipeline; the notebook is
not executed. Cell numbers are those of talkingdata-learning.ipynb.

  frame    — what the author derives from the event tables, per device, not fitted to
             anything, so columns of the frame: `app_lab`, the bag of app labels (cells
             72–88: the label ids of an app joined by spaces, the labels of the apps of an
             event joined, an app without labels "nan"; an event without apps "Missing";
             the events of a device joined), and the latest, earliest and most frequent
             hour of the device's events (cells 82–86; `Counter.most_common(1)`, a tie
             goes to the hour seen first). A device without events has gaps there. The
             brand and model come from the frame (cell 42 keeps the first row of a device,
             as check-data joins it), so MSS disturbs them (20.10/4); `n_events` is not
             used by the author.
  features — brand and model stripped and lower-cased, the model prefixed by the brand
             (cell 48); `app_lab`, a gap as "Missing", counted by
             CountVectorizer(binary=True) into dense 0/1 columns (cells 100–102); one-hot
             of brand, brand+model and the three hours (cell 104, pd.get_dummies, a gap
             gives no column); column order as the author's frame. Like the author's
             train/test concatenation (cell 14), it is fitted on every row at once: the
             training part first, the holdout after.
  model    — groups label encoded (cell 109); 80 % of the training rows drawn by
             train_test_split (cell 116), the other 20 % only watched, never stopped on;
             xgb.train multi:softprob, 12 classes, gbtree, eta 0.3, 140 rounds (cell
             116); predictions from the first best_iteration rounds (cell 117), which
             without early stopping is 139 of 140 in the author's xgboost (0.81
             training.py: `best_iteration = nboost - 1`) — kept.

The author's train_test_split has no seed; it is seeded with the model seed (user
decision 01.11 (a)). The booster has no randomness of its own (no subsampling) and is
left at xgboost's default seed, as in the notebook. Behaviour on today's libraries
(20.10/7), the same as the E71 check gives the original: xgboost 3 builds trees by
`hist`; `ntree_limit` is `iteration_range`; the removed `silent` is not passed. Threads
are CES_N_JOBS where the original takes every core.

Not carried over: EDA, counts and plots (cells 6–66, 68, 70, 73, 75, 77, 79, 81, 89,
92, 94–98, 103, 105–108, 110), the commented-out logistic regression, cross-validation
and random forest (cells 112–115, 118–119), the watchlist's printed mlogloss (cell 116,
no effect on the model), the probability file (cells 122–125).

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
mlogloss, predictions are the argmax group. The notebook kept no outputs, so condition
3 of E70 is checked against a prior-only DummyClassifier.

Data: the competition's training frame as check-data built it (E65) with `app_lab` and
the hours from app_labels, app_events and events, cached as <data_dir>/frame.parquet on
first load.
"""

import os
from collections import Counter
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

NAME = "kylingu/talkingdata-learning"
COMPETITION = "talkingdata-mobile-user-demographics"
TASK = "multiclass"
TARGET = "group"
METRIC = "mlogloss"
MSS_COLUMNS = ("device_model", "n_events", "phone_brand")  # 20.10/4
# The booster's settings live inside the wrapper; mpfi moves them by name (PPS).
MODEL_PARAMS = ("eta", "num_boost_round")
SPLIT_SEED = kaggle.SPLIT_SEED
KEY = "device_id"
HOURS = ["time_most", "time_large", "time_small"]

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))


def _joined(x: pd.Series) -> str:
    return " ".join(str(s) for s in x)


def _event_columns(folder: Path, devices: set[int]) -> pd.DataFrame:
    app_lab = pd.read_csv(folder / "app_labels.csv.zip")
    app_lab = app_lab.groupby("app_id")["label_id"].apply(_joined)
    events = pd.read_csv(folder / "events.csv.zip", usecols=["event_id", "device_id", "timestamp"])
    events = events[events[KEY].isin(devices)].copy()
    wanted = set(events["event_id"])
    app_ev = pd.concat(
        chunk[chunk["event_id"].isin(wanted)]
        for chunk in pd.read_csv(folder / "app_events.csv.zip", usecols=["event_id", "app_id"],
                                 chunksize=2_000_000)
    )
    app_ev["app_lab"] = app_ev["app_id"].map(app_lab)
    app_ev = app_ev.groupby("event_id")["app_lab"].apply(_joined)
    events["app_lab"] = events["event_id"].map(app_ev)
    events["hour"] = pd.to_datetime(events["timestamp"]).dt.hour
    by_device = events.groupby(KEY)["hour"]
    out = pd.DataFrame({
        "time_most": by_device.apply(lambda x: Counter(x).most_common(1)[0][0]),
        "time_large": by_device.apply(lambda x: max(x)),
        "time_small": by_device.apply(lambda x: min(x)),
    })
    events["app_lab"] = events["app_lab"].fillna("Missing")
    out["app_lab"] = events.groupby(KEY)["app_lab"].apply(_joined)
    return out


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    folder = Path(kaggle.frame_cli.DATA_DIR) / COMPETITION / "data"
    side = _event_columns(folder, set(frame[KEY]))
    for column in ["app_lab", *HOURS]:
        frame[column] = frame[KEY].map(side[column]).astype(float if column in HOURS else object)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


class AuthorFeatures(BaseEstimator, TransformerMixin):
    """Cells 48, 100–104: binary bag of app labels, then one-hot brand, model and hours."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorFeatures":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X[[KEY, "phone_brand", "device_model", "app_lab", *HOURS]].copy()
        df["phone_brand"] = df["phone_brand"].map(str.strip).map(str.lower)
        df["device_model"] = df["device_model"].map(str.strip).map(str.lower)
        df["device_model"] = df["phone_brand"].str.cat(df["device_model"])
        vectorizer = CountVectorizer(binary=True)
        bag = vectorizer.fit_transform(df["app_lab"].fillna("Missing"))
        labels = pd.DataFrame(bag.toarray(), columns=vectorizer.get_feature_names_out(),
                              index=df.index)
        df = pd.concat([df.drop(columns=["app_lab"]), labels], axis=1)
        df = pd.get_dummies(df, columns=["phone_brand", "device_model", *HOURS])
        return df.drop(columns=[KEY])


class HeldOutXGBoost(ClassifierMixin, BaseEstimator):
    """Cells 109, 116–117: xgb.train on 80 % of the rows it is given, 139 rounds predicted."""

    def __init__(self, eta: float = 0.3, num_boost_round: int = 140,
                 train_size: float = 0.80, random_state: int = 0) -> None:
        self.eta = eta
        self.num_boost_round = num_boost_round
        self.train_size = train_size
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y: Any) -> "HeldOutXGBoost":
        self.classes_, codes = np.unique(np.asarray(y), return_inverse=True)
        X_train, _, y_train, _ = train_test_split(
            X, codes, train_size=self.train_size, random_state=self.random_state
        )
        params = {"objective": "multi:softprob", "num_class": len(self.classes_),
                  "booster": "gbtree", "eval_metric": "mlogloss", "eta": self.eta,
                  "nthread": N_JOBS}
        self.booster_ = xgb.train(params, xgb.DMatrix(X_train, y_train), self.num_boost_round)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        # xgboost 0.81 set best_iteration to nboost - 1 without early stopping; xgboost 3
        # leaves it undefined, so the 139 rounds are named here.
        return self.booster_.predict(
            xgb.DMatrix(X), iteration_range=(0, self.booster_.num_boosted_rounds() - 1)
        )

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.classes_[self.predict_proba(X).argmax(axis=1)]


def build_pipeline() -> Pipeline:
    return Pipeline([("features", AuthorFeatures()), ("model", HeldOutXGBoost())])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    train, held = frame.loc[~test], frame.loc[test]
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    prepare, model = pipeline[:-1], pipeline.steps[-1][1]
    features = prepare.fit_transform(pd.concat([train, held]).drop(columns=[TARGET]))
    model.fit(features.iloc[: len(train)], train[TARGET])
    probabilities = model.predict_proba(features.iloc[len(train):])
    classes = model.classes_
    metric = log_loss(held[TARGET], probabilities, labels=classes)
    return RunResult(
        float(metric), held.index.to_numpy(), classes[probabilities.argmax(axis=1)]
    )
