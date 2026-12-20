"""CES adapter: Kaggle kernel hulkbulk/low-ram-bag-of-apps-python-2-7 (E70, 05.11.2026).

talkingdata-mobile-user-demographics: the 12 gender-age groups of a phone's owner.
The author's script re-expressed as a scikit-learn Pipeline; the script is not executed.
Line numbers are those of low-ram-bag-of-apps-python-2-7.py.

  frame    — the competition's training frame (E65) plus `app_lab`, the author's bag of
             apps (lines 22–47): per app the label ids of app_labels joined by spaces, per
             event the bags of its apps in app_events, per device the bags of its events;
             an app without labels and an event without apps give the token "nan", a
             device without events has no bag (NaN). These are the author's data, not
             fitted to anything, so they are a column of the frame, as the side-table
             means of the accepted shivamb adapter; MSS disturbs the competition's own
             columns (20.10/4). Brand and model come from the frame's join of
             phone_brand_device_model, first row per device, as lines 53–55.
  text     — `AuthorText` (lines 99–100): phone_brand, device_model and app_lab as
             strings joined by spaces; a missing value is the string "nan", what
             `astype(np.str)` gave the author (the E71 original gets it with the
             compatibility patch named in original-env/patches.md).
  tfidf    — TfidfVectorizer(min_df=1) (lines 98, 101), fitted on the training part and
             the holdout together, as the author fits it on train and test together
             (line 94); `run` passes both, the training part first.
  model    — `SplitXGB` (lines 107–135): group labels encoded (lines 108–110), 80 % of
             the training rows drawn by train_test_split (line 115), xgboost
             multi:softprob, 12 classes, gbtree, eta 0.2, 65 rounds (lines 121–133), class
             probabilities of the test rows (line 135).

Seeds: the author's train_test_split has no seed (01.11 a): it takes the run's model
seed. xgboost's library default seed (0) is replaced by the run's seed; with no row or
column sampling the booster does not use it. The 20 % the split holds back is only
evaluated (the watchlist prints mlogloss per round, line 132) and never used for the
fit; the printing is not carried over. Line 135 predicts with
`ntree_limit=gbm.best_iteration`: xgboost 3 has no ntree_limit and no best_iteration
without early stopping, so the prediction takes every round, today's behaviour (20.10/7,
05.11 s), as the E71 original does after its repair (original-env/patches.md).

Not carried over: the submission file (lines 138–141); unused imports (FeatureHasher,
CountVectorizer, OneHotEncoder, LogisticRegression, log_loss).

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
mlogloss, predictions are the argmax group.

Data: the competition's training frame as check-data built it (E65) with app_lab, cached
as <data_dir>/frame.parquet on first load; app_labels.csv.zip, app_events.csv.zip and
events.csv.zip of the Kaggle download (dataset/kaggle_data).
"""

import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import log_loss
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "hulkbulk/low-ram-bag-of-apps-python-2-7"
COMPETITION = "talkingdata-mobile-user-demographics"
TASK = "multiclass"
TARGET = "group"
METRIC = "mlogloss"
MSS_COLUMNS = ("device_model", "n_events", "phone_brand")  # 20.10/4
# The booster's settings live inside the wrapper; mpfi moves them by name (PPS).
MODEL_PARAMS = ("eta", "num_boost_round")
SPLIT_SEED = kaggle.SPLIT_SEED
TEXT_COLUMNS = ["phone_brand", "device_model", "app_lab"]

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))
PARAMS = {"objective": "multi:softprob", "num_class": 12, "booster": "gbtree",
          "eval_metric": "mlogloss", "silent": 1}


def _joined(x: pd.Series) -> str:
    return " ".join(str(s) for s in x)


def _bags(folder: Path) -> pd.Series:
    """Lines 22–47: per device, the label ids of the apps of all its events."""
    app_lab = pd.read_csv(folder / "app_labels.csv.zip")
    app_lab = app_lab.groupby("app_id")["label_id"].apply(_joined)
    app_ev = pd.read_csv(folder / "app_events.csv.zip", usecols=["event_id", "app_id"])
    app_ev["app_lab"] = app_ev["app_id"].map(app_lab)
    app_ev = app_ev.groupby("event_id")["app_lab"].apply(_joined)
    events = pd.read_csv(folder / "events.csv.zip", usecols=["event_id", "device_id"])
    events["app_lab"] = events["event_id"].map(app_ev)
    return events.groupby("device_id")["app_lab"].apply(_joined)


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    folder = Path(kaggle.frame_cli.DATA_DIR) / COMPETITION / "data"
    frame["app_lab"] = frame["device_id"].map(_bags(folder))
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


class AuthorText(BaseEstimator, TransformerMixin):
    """Lines 99–100: the three columns as one space-joined string, "nan" for a gap."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorText":
        return self

    def transform(self, X: pd.DataFrame) -> pd.Series:
        parts = [X[c].map(lambda s: "nan" if pd.isna(s) else str(s)) for c in TEXT_COLUMNS]
        return parts[0].str.cat(parts[1:], sep=" ")


class SplitXGB(ClassifierMixin, BaseEstimator):
    """Lines 107–135: xgboost on 80 % of the rows it is given, drawn at random_state."""

    def __init__(self, eta: float = 0.2, num_boost_round: int = 65, train_size: float = 0.8,
                 random_state: int = 0) -> None:
        self.eta = eta
        self.num_boost_round = num_boost_round
        self.train_size = train_size
        self.random_state = random_state

    def fit(self, X: Any, y: Any) -> "SplitXGB":
        encoder = LabelEncoder()
        labels = encoder.fit_transform(np.asarray(y))
        # A str array, not object: compare.py reads the stored predictions without pickle.
        self.classes_ = encoder.classes_.astype(str)
        X_train, _, y_train, _ = train_test_split(
            X, labels, train_size=self.train_size, random_state=self.random_state
        )
        params = {**PARAMS, "eta": self.eta, "seed": self.random_state, "nthread": N_JOBS}
        self.booster_ = xgb.train(params, xgb.DMatrix(X_train, y_train), self.num_boost_round)
        return self

    def predict_proba(self, X: Any) -> np.ndarray:
        return self.booster_.predict(xgb.DMatrix(X))

    def predict(self, X: Any) -> np.ndarray:
        return self.classes_[self.predict_proba(X).argmax(axis=1)]


def build_pipeline() -> Pipeline:
    return Pipeline([
        ("text", AuthorText()),
        ("tfidf", TfidfVectorizer(min_df=1)),
        ("model", SplitXGB()),
    ])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    train, held = frame.loc[~test], frame.loc[test]
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    prepare, model = pipeline[:-1], pipeline.steps[-1][1]
    features = prepare.fit_transform(pd.concat([train, held]).drop(columns=[TARGET]))
    model.fit(features[: len(train)], train[TARGET].to_numpy())
    probabilities = model.predict_proba(features[len(train):])
    metric = log_loss(held[TARGET], probabilities, labels=model.classes_)
    return RunResult(
        float(metric), held.index.to_numpy(), model.classes_[probabilities.argmax(axis=1)]
    )
