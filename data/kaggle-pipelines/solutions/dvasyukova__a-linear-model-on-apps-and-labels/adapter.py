"""CES adapter: Kaggle kernel dvasyukova/a-linear-model-on-apps-and-labels (E70, 03.11.2026).

talkingdata-mobile-user-demographics: the 12 gender-age groups of a phone's owner.
The notebook's final model re-expressed as a scikit-learn Pipeline; the notebook is not
executed. Cell numbers are those of a-linear-model-on-apps-and-labels.ipynb.

  frame    — the installed apps and app labels of a device (cells 3, 11, 15, 16): the
             app_ids of every app_events row of the device's events, and the label_ids
             app_labels gives those apps, each kept once, as space-joined columns `apps`
             and `labels` (empty for a device without events). These are the author's
             data, not fitted to anything, so they are columns of the frame; brand and
             model come from the frame (cell 3 keeps the first phone row of a device, as
             check-data joins it), so MSS disturbs them (20.10/4).
  features — one-hot brand (cell 7), one-hot brand+model string (cell 9:
             `phone_brand.str.cat(device_model)`), indicator of every installed app
             (cells 11, 13) and of every label of those apps (cells 15–17), stacked in
             this order as one sparse CSR matrix (cell 19). Columns in LabelEncoder
             order (sorted values). The author fits the encoders on the whole phone,
             app_events and app_labels tables; here on the training part, values unseen
             there dropped. A column without a single training row gets weight zero in
             an L2 logistic regression, so the predictions do not depend on it.
  model    — groups as labels (cell 21); LogisticRegression(C=0.02, multinomial, lbfgs)
             fitted on all training rows (cell 31). The C is the one the author picks
             from the curve of cell 24 (cell 25).

Behaviour on today's libraries (20.10/7), the same as the E71 check gives the original:
scikit-learn 1.9 removed `multi_class`; lbfgs fits the multinomial model by default, so
the parameter is not passed. max_iter is the default 100 in both versions; the fit stops
there without converging, in the adapter and the original alike. The model has no
randomness: the model seed changes nothing.

Not carried over: the cross-validation helper and the C search on one stratified fold
(cells 22–28, they print log losses and pick C, which is fixed here), the plot (cell 24),
the submission file (cell 32).

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
mlogloss, predictions are the argmax group. The notebook kept no outputs, so condition 3
of E70 is checked against a prior-only DummyClassifier.

Data: the competition's training frame as check-data built it (E65) with `apps` and
`labels` from events, app_events and app_labels, cached as <data_dir>/frame.parquet on
first load.
"""

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.pipeline import Pipeline

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "dvasyukova/a-linear-model-on-apps-and-labels"
COMPETITION = "talkingdata-mobile-user-demographics"
TASK = "multiclass"
TARGET = "group"
METRIC = "mlogloss"
MSS_COLUMNS = ("device_model", "n_events", "phone_brand")  # 20.10/4
SPLIT_SEED = kaggle.SPLIT_SEED
KEY = "device_id"


def _joined(values: pd.Series) -> str:
    return " ".join(str(v) for v in sorted(set(values)))


def _apps_and_labels(folder: Path, devices: set[int]) -> pd.DataFrame:
    events = pd.read_csv(folder / "events.csv.zip", usecols=["event_id", KEY])
    events = events[events[KEY].isin(devices)]
    wanted = set(events["event_id"])
    app_events = pd.concat(
        chunk[chunk["event_id"].isin(wanted)]
        for chunk in pd.read_csv(folder / "app_events.csv.zip", usecols=["event_id", "app_id"],
                                 chunksize=2_000_000)
    )
    device_apps = (app_events.merge(events, on="event_id")[[KEY, "app_id"]]
                   .drop_duplicates())
    app_labels = pd.read_csv(folder / "app_labels.csv.zip")
    device_labels = device_apps.merge(app_labels, on="app_id")[[KEY, "label_id"]]
    return pd.DataFrame({
        "apps": device_apps.groupby(KEY)["app_id"].apply(_joined),
        "labels": device_labels.groupby(KEY)["label_id"].apply(_joined),
    })


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    folder = Path(kaggle.frame_cli.DATA_DIR) / COMPETITION / "data"
    bags = _apps_and_labels(folder, set(frame[KEY]))
    frame = frame.join(bags, on=KEY)
    frame[["apps", "labels"]] = frame[["apps", "labels"]].fillna("")
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def _tokens(column: pd.Series) -> list[list[int]]:
    return [[int(t) for t in s.split()] for s in column.astype(object).fillna("").map(str)]


def _one_hot(values: list[list[Any]], vocabulary: pd.Index) -> csr_matrix:
    rows = np.repeat(np.arange(len(values)), [len(v) for v in values])
    flat = [t for v in values for t in v]
    cols = vocabulary.get_indexer(pd.Index(flat, dtype=vocabulary.dtype)) if flat else np.array([], int)
    keep = cols >= 0
    return csr_matrix((np.ones(int(keep.sum())), (rows[keep], cols[keep])),
                      shape=(len(values), len(vocabulary)))


class AppsAndLabels(BaseEstimator, TransformerMixin):
    """Cells 7–19: brand, brand+model, apps and labels one-hot, stacked."""

    def _columns(self, X: pd.DataFrame) -> list[list[list[Any]]]:
        brand = X["phone_brand"].astype(object).map(str)
        model = brand + X["device_model"].astype(object).map(str)
        return [[[v] for v in brand], [[v] for v in model], _tokens(X["apps"]), _tokens(X["labels"])]

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AppsAndLabels":
        dtypes = (object, object, np.int64, np.int64)
        self.vocabularies_ = [
            pd.Index(np.unique(np.array([t for v in values for t in v], dtype=dtype)))
            for values, dtype in zip(self._columns(X), dtypes)
        ]
        return self

    def transform(self, X: pd.DataFrame) -> csr_matrix:
        parts = [_one_hot(values, vocabulary)
                 for values, vocabulary in zip(self._columns(X), self.vocabularies_)]
        return hstack(parts, format="csr")


def build_pipeline() -> Pipeline:
    return Pipeline([
        ("features", AppsAndLabels()),
        ("model", LogisticRegression(C=0.02, solver="lbfgs")),
    ])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    features = frame.drop(columns=[TARGET])
    pipeline.fit(features.loc[~test], frame.loc[~test, TARGET].astype(object))
    probabilities = pipeline.predict_proba(features.loc[test])
    classes = pipeline.classes_
    metric = log_loss(frame.loc[test, TARGET].astype(object), probabilities, labels=classes)
    return RunResult(
        float(metric), frame.index[test].to_numpy(), classes[probabilities.argmax(axis=1)]
    )
