"""CES adapter: Kaggle kernel kyuhwanjung2/shelteranimal-2022-abl (E70, 04.11.2026).

shelter-animal-outcomes: the outcome of an animal leaving the Austin shelter (five
classes). The notebook's LightGBM model re-expressed as a scikit-learn Pipeline; the
notebook is not executed. Cell numbers are those of shelteranimal-2022-abl.ipynb.

  features — the author's feature code, kept as written (cells 4–23): the training and
             test tables concatenated (cell 4); Breed as TF-IDF with the default
             TfidfVectorizer (cells 7–8) reduced by TruncatedSVD to 5 components
             (cells 14–17), both fitted on train and test rows together; ID, AnimalID,
             DateTime and Name dropped (cell 20; OutcomeType and OutcomeSubtype are not
             features); every text column label encoded within each part (cells 21–22:
             train and test are encoded apart, so the codes of the two parts need not
             mean the same value — kept), gaps filled with -1 (cell 23). Like the
             author's concatenation, it is fitted on every row at once: the training
             part first, the holdout after (`first_part` rows).
  model    — LGBMClassifier(learning_rate=0.1, n_estimators=1000), otherwise defaults
             (cells 24–26), predict_proba on the test part.

Seeds: TruncatedSVD is unseeded in cell 14 (randomized solver), so it takes the run's
model seed (01.11 a); LightGBM's library default seed is replaced by the run seed.
n_jobs is CES_N_JOBS, as in the E71 original (n_jobs=4).

Behaviour on today's libraries (20.10/7), the same as the E71 check gives the original:
text columns are object columns, as pandas read them in 2022 (pandas 3 reads them as
str, which cell 21's `dtypes == object` would not pick, and LightGBM refuses text).

Not carried over: the listing of input files (cell 0), displays and prints (cells 3,
5, 6, 9–13, 18, 27, 30), the submission file (cells 28–31; its columns are the
predict_proba classes in sorted order, which is the order here too).

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`),
stratified; metric multiclass log loss as the competition scores it, predictions are
the most probable class.

Data: the competition's training frame as check-data built it (E65; OutcomeSubtype is
a training-only column and not in it), cached as <data_dir>/frame.parquet.
"""

import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import log_loss
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "kyuhwanjung2/shelteranimal-2022-abl"
COMPETITION = "shelter-animal-outcomes"
TASK = "multiclass"
TARGET = "OutcomeType"
METRIC = "mlogloss"
MSS_COLUMNS = ("DateTime", "Name", "SexuponOutcome")  # 20.10/4; the author drops the first two
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))
DROPPED = ['OutcomeType', 'OutcomeSubtype', 'ID', 'AnimalID', 'DateTime', 'Name']


class AuthorFeatures(BaseEstimator, TransformerMixin):
    """Cells 4–23 over every row; label encoding is done within each part, as the author does."""

    def __init__(self, first_part: int = 0, n_components: int = 5, random_state: int = 0) -> None:
        self.first_part = first_part
        self.n_components = n_components
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorFeatures":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        alldata = X.astype({c: object for c in X.columns if pd.api.types.is_string_dtype(X[c])})
        alldata = alldata.reset_index(drop=True)
        breed_text = TfidfVectorizer().fit_transform(alldata['Breed'])
        svd = TruncatedSVD(n_components=self.n_components, random_state=self.random_state)
        breed = pd.DataFrame(svd.fit_transform(breed_text))
        alldata = pd.concat([alldata, breed], axis=1)
        cut = self.first_part or len(alldata)
        parts = []
        for part in (alldata[:cut], alldata[cut:]):
            if len(part) == 0:
                continue
            part = part.drop(columns=[c for c in DROPPED if c in part.columns])
            for i in part.columns[part.dtypes == object]:
                part[i] = LabelEncoder().fit_transform(list(part[i]))
            parts.append(part.fillna(-1))
        return pd.concat(parts)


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
        ("features", AuthorFeatures()),
        ("model", LGBMClassifier(learning_rate=0.1, n_estimators=1000, n_jobs=N_JOBS)),
    ])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    train, held = frame.loc[~test], frame.loc[test]
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    if "features" in pipeline.named_steps:
        pipeline.set_params(features__first_part=len(train))
    prepare, model = pipeline[:-1], pipeline.steps[-1][1]
    features = prepare.fit_transform(pd.concat([train, held]).drop(columns=[TARGET]))
    model.fit(features.iloc[:len(train)], train[TARGET])
    probabilities = model.predict_proba(features.iloc[len(train):])
    classes = np.asarray(model.classes_, dtype=str)
    metric = log_loss(held[TARGET], probabilities, labels=classes)
    # str, not object: ces_runner stores predictions in .npz and loads them without pickle.
    return RunResult(
        float(metric), held.index.to_numpy(), classes[probabilities.argmax(axis=1)]
    )
