"""CES adapter: Kaggle kernel chaozhang/brand-and-model-a-to-b (E70, 01.11.2026).

talkingdata-mobile-user-demographics: the 12 gender-age groups of a phone's owner.
The notebook's final model re-expressed as a scikit-learn Pipeline; the notebook is not
executed. Cell numbers are those of the .ipynb. The kernel is a fork of the same
benchmark notebook as gouxute1/brand-and-model-based-benchmarks-9a468fec; the two differ
only in cell 2, and this adapter repeats that one's model.

  split    — cell 2 splits gender_age_train.csv into part A (the first 37323 rows,
             trained on) and part B (the remaining rows, predicted in cells 65–67; its
             labels are never read). That is the author's own holdout, and by 20.10/2
             CES uses the competition's shared holdout instead: the model is fitted on
             the shared training part and predicts the shared holdout.
  phone    — the brand and model of a device from phone_brand_device_model.csv, the
             first row of a duplicated device_id (cell 29); the competition frame
             carries them as columns (E65).
  features — the brand+model string (cell 33: `phone_brand.str.cat(device_model)`, label
             encoded there; a label code and the string group the same devices; so does
             the brand code of the same cell and the brand string).
  model    — `GenderAgeGroupProb` (cell 58): per value of a column, the share of each group,
             smoothed towards the overall group shares with prior_weight 40; unseen values
             get the overall shares. Fitted once on the brand and once on the brand+model
             string, probabilities averaged half and half (cells 63, 66, 67) — a soft vote.

Not carried over: EDA and plots (cells 4–47), the 1/n_classes and class-share
benchmarks (cells 14, 16), the gender-only `GenderProb` and the prior_weight curves
(cells 50–61), which pick the 40 used in the final model, the 10-fold CV of the blend
(cell 63); the submission file (cell 67). The model has no randomness: the model seed
changes nothing.

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
mlogloss, predictions are the argmax group. The notebook kept no outputs, so condition 3
of E70 is checked against a prior-only DummyClassifier.

Data: the competition's training frame as check-data built it (E65), cached as
<data_dir>/frame.parquet on first load.
"""

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.ensemble import VotingClassifier
from sklearn.metrics import log_loss
from sklearn.pipeline import Pipeline

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "chaozhang/brand-and-model-a-to-b"
COMPETITION = "talkingdata-mobile-user-demographics"
TASK = "multiclass"
TARGET = "group"
METRIC = "mlogloss"
MSS_COLUMNS = ("device_model", "n_events", "phone_brand")  # 20.10/4
# The smoothing of the group shares is the model's one setting; mpfi looks for named ones.
MODEL_PARAMS = ("brand__prior_weight", "model__prior_weight")
SPLIT_SEED = kaggle.SPLIT_SEED
PRIOR_WEIGHT = 40.0


class BrandModel(BaseEstimator, TransformerMixin):
    def fit(self, X: pd.DataFrame, y: Any = None) -> "BrandModel":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return X.assign(brand_model=X["phone_brand"].astype(str) + X["device_model"].astype(str))


class GroupShares(ClassifierMixin, BaseEstimator):
    """The author's GenderAgeGroupProb: group shares per value of `by`, smoothed to the prior."""

    def __init__(self, by: str = "phone_brand", prior_weight: float = PRIOR_WEIGHT) -> None:
        self.by = by
        self.prior_weight = prior_weight

    def fit(self, X: pd.DataFrame, y: Any) -> "GroupShares":
        labels = pd.Series(np.asarray(y), index=X.index)
        self.classes_ = np.unique(labels)
        self.prior_ = labels.value_counts(normalize=True).reindex(self.classes_)
        counts = pd.crosstab(X[self.by], labels).reindex(columns=self.classes_, fill_value=0)
        self.shares_ = counts.add(self.prior_weight * self.prior_).div(
            counts.sum(axis=1) + self.prior_weight, axis=0
        )
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        shares = self.shares_.reindex(X[self.by].to_numpy())
        return shares.fillna(self.prior_).to_numpy()

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.classes_[self.predict_proba(X).argmax(axis=1)]


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    vote = VotingClassifier(
        [
            ("brand", GroupShares(by="phone_brand")),
            ("model", GroupShares(by="brand_model")),
        ],
        voting="soft",
    )
    return Pipeline([("features", BrandModel()), ("model", vote)])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    features = frame.drop(columns=[TARGET])
    pipeline.fit(features.loc[~test], frame.loc[~test, TARGET])
    probabilities = pipeline.predict_proba(features.loc[test])
    classes = pipeline.classes_
    metric = log_loss(frame.loc[test, TARGET], probabilities, labels=classes)
    return RunResult(
        float(metric), frame.index[test].to_numpy(), classes[probabilities.argmax(axis=1)]
    )
