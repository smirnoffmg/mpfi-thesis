"""CES adapter: Kaggle kernel xiaoml/bag-of-app-id-python-2-27392 (E70, 01.11.2026).

talkingdata-mobile-user-demographics: the 12 gender-age groups of a phone's owner.
The kernel's script re-expressed as a scikit-learn Pipeline; the script itself is not
executed. Line numbers are those of bag-of-app-id-python-2-27392.py.

  features — one binary sparse matrix of three token kinds per device (l. 20–125):
             "phone_brand:<brand>" and "device_model:<model>" (l. 54–59, 88–92; the
             model token alone, without the brand, as the author writes it) and
             "app_id:<id>" for every app seen in the device's events (l. 23–51, set per
             event, then set per device). Columns are the distinct tokens in sorted
             order, as LabelEncoder orders them (l. 116–119); the empty-column filter
             (l. 123) never fires, every token comes from some device. Like the
             author's concatenation of train and test (l. 81–83, 98–110), the
             vocabulary is fitted on every row at once: the training part and the
             holdout.
  select   — SelectPercentile(f_classif, percentile 23) fitted on 90 % of the
             training rows, train_test_split(train_size .90, random_state 10)
             (l. 130–143); applied to all of them.
  model    — xgboost gblinear, multi:softprob, eta 0.07, alpha 3, max_depth 6 (unused by
             gblinear), 40 rounds on all training rows (l. 151–170, the second
             `xgb.train`).

Not carried over: the unused imports; the first `xgb.train` on the 90 % split with a
watchlist and early stopping (l. 162–164) — it only prints the validation mlogloss, its
model is overwritten before predicting (l. 167); the submission file (l. 171–175).

Behaviour on today's libraries (20.10/7), the same as the E71 check gives the original:
xgboost 3.4 scales gblinear's alpha by the number of training rows (as the E70 note on
anokas/sparse-xgboost-starter-2-26857 found), so with alpha 3 every feature weight stays
zero and only the per-class bias is learned: the pipeline predicts the same
probabilities, and the same group, for every device. That is what both the adapter and
the original do here; it is not a transfer error under 20.10/7.

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
mlogloss, predictions are the argmax group. The selection split takes 10 + model seed
(the author's 10 at seed 0); gblinear runs on one thread, so it is deterministic.

Data: the competition's training frame as check-data built it (E65), plus per-device
app bags (column `apps`) from app_events.csv.zip
(sha256 ffc451310e367970e6cfc2cc9759c66c065f67d2d5160ca69574fd6636392cfa) and
events.csv.zip (f7ad2b09dfa78bf8cb8e1e230db901fa834ea1099a10b3f03c6c27ec39574a96),
cached as <data_dir>/frame.parquet on first load.
"""

import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.feature_selection import SelectPercentile, f_classif
from sklearn.metrics import log_loss
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "xiaoml/bag-of-app-id-python-2-27392"
COMPETITION = "talkingdata-mobile-user-demographics"
TASK = "multiclass"
TARGET = "group"
METRIC = "mlogloss"
MSS_COLUMNS = ("device_model", "n_events", "phone_brand")  # 20.10/4
SPLIT_SEED = kaggle.SPLIT_SEED
AUTHOR_SPLIT_SEED = 10

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))


def _app_bags(folder: Path) -> pd.Series:
    events = pd.read_csv(folder / "events.csv.zip", usecols=["event_id", "device_id"])
    apps = pd.read_csv(folder / "app_events.csv.zip", usecols=["event_id", "app_id"])
    pairs = apps.merge(events, on="event_id")[["device_id", "app_id"]].drop_duplicates()
    return pairs.groupby("device_id")["app_id"].agg(lambda s: " ".join(map(str, sorted(s))))


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    bags = _app_bags(Path(kaggle.frame_cli.DATA_DIR) / COMPETITION / "data")
    frame["apps"] = frame["device_id"].map(bags).fillna("")
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def _tokens(row: tuple[Any, Any, str]) -> list[str]:
    brand, model, apps = row
    return ["phone_brand:" + str(brand), "device_model:" + str(model)] + [
        "app_id:" + a for a in apps.split()
    ]


class DeviceTokens(BaseEstimator, TransformerMixin):
    """The author's user-item matrix: brand, model and app tokens of each device."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "DeviceTokens":
        return self

    def transform(self, X: pd.DataFrame) -> list[tuple[Any, Any, str]]:
        return list(zip(X["phone_brand"], X["device_model"], X["apps"], strict=True))


class SplitSelect(BaseEstimator, TransformerMixin):
    """SelectPercentile fitted on the author's 90 % split of the training rows (l. 130–143)."""

    def __init__(self, percentile: int = 23, random_state: int = 0) -> None:
        self.percentile = percentile
        self.random_state = random_state

    def fit(self, X: Any, y: Any) -> "SplitSelect":
        X_fit, _, y_fit, _ = train_test_split(
            X, y, train_size=0.90, random_state=AUTHOR_SPLIT_SEED + self.random_state
        )
        self.selector_ = SelectPercentile(f_classif, percentile=self.percentile).fit(X_fit, y_fit)
        return self

    def transform(self, X: Any) -> Any:
        return self.selector_.transform(X)


def build_pipeline() -> Pipeline:
    vocabulary = CountVectorizer(analyzer=_tokens, binary=True, dtype=np.float64)
    model = XGBClassifier(
        booster="gblinear",
        objective="multi:softprob",
        eval_metric="mlogloss",
        learning_rate=0.07,
        max_depth=6,
        reg_alpha=3,
        n_estimators=40,
        random_state=0,
        n_jobs=N_JOBS,
    )
    return Pipeline(
        [
            ("tokens", DeviceTokens()),
            ("vocabulary", vocabulary),
            ("select", SplitSelect()),
            ("model", model),
        ]
    )


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    train, held = frame.loc[~test], frame.loc[test]
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    classes = np.unique(train[TARGET])
    y = np.searchsorted(classes, train[TARGET].to_numpy())
    names = [name for name, _ in pipeline.steps]
    rest: Any = pipeline
    fit_rows, held_rows = train.drop(columns=[TARGET]), held.drop(columns=[TARGET])
    if "vocabulary" in names:
        # The author's vocabulary spans train and test devices together (l. 81–123).
        cut = names.index("vocabulary") + 1
        matrix = pipeline[:cut].fit_transform(pd.concat([fit_rows, held_rows]))
        fit_rows, held_rows = matrix[: len(train)], matrix[len(train) :]
        rest = pipeline[cut:]
    rest.fit(fit_rows, y)
    probabilities = rest.predict_proba(held_rows)
    y_test = np.searchsorted(classes, held[TARGET].to_numpy())
    metric = log_loss(y_test, probabilities, labels=np.arange(len(classes)))
    return RunResult(
        float(metric), held.index.to_numpy(), classes[probabilities.argmax(axis=1)]
    )
