"""CES adapter: Kaggle kernel autoptr/learning-pandas-follow-by-experts-i (E70 rules, full transfer 03.11.2026).

talkingdata-mobile-user-demographics: the 12 gender-age groups of a phone's owner.
The script's final model re-expressed as a scikit-learn Pipeline; the script is not
executed. Line numbers are those of original/learning-pandas-follow-by-experts-i.py (a
Kaggle script with notebook comments; the same code as dvasyukova's "Brand and model
based benchmarks", with Chinese notes of the author on top).

  frame    — gender_age_train joined with phone_brand_device_model, duplicate device_ids
             dropped keeping the first row (l. 45, 83, 105, 194); here the competition
             frame of check-data (E65) carries phone_brand and device_model per device.
  features — the brand label code (l. 110–111) and the brand+model string
             (l. 112: `phone_brand.str.cat(device_model)`, label encoded l. 113–114; a
             label code and the string group the same devices, so the strings are used).
  model    — `GenderAgeGroupProb` (l. 260–278): per value of a column, the share of each
             group, smoothed towards the overall group shares with prior_weight 40; unseen
             values get the overall shares. Fitted on the whole training part once on the
             brand and once on brand+model, probabilities averaged half and half
             (l. 319–325) — a soft vote. The target is label encoded (l. 65–67); its
             classes are the sorted group names, as `classes_` here.

Not carried over: EDA, duplicates inspection and plots (l. 47–62, 84–104, 106–108,
115–191), the 1/n and class-share benchmarks (l. 63–81), the gender-only `GenderProb`
and the 10-fold prior_weight curves (l. 195–300), which pick the 40 used in the final
model, the 10-fold CV of the blend (l. 302–313); the submission file (l. 323–325). The
model has no randomness: the model seed changes nothing (KFold random_state 0 is used
only by the CV cells, not by the final fit).

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
mlogloss, predictions are the argmax group. The script prints only CV log losses on
the full Kaggle train; condition 3 of E70 is checked against a prior-only
DummyClassifier on the shared holdout.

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

NAME = "autoptr/learning-pandas-follow-by-experts-i"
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
