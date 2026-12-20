"""CES adapter: Kaggle kernel chaithanyaks/higgs-boson (E70).

higgs-boson: whether an event is a Higgs boson decay (signal, Label "s") or background.
The notebook's model re-expressed as a scikit-learn Pipeline; the notebook is not
executed. Cell numbers are those of higgs-boson.ipynb.

  columns  — EventId, Weight and Label are not features (cell 4); Weight is the sample
             weight of every fit (cells 4, 58: `w_full`, `sample_weight=w_tr`).
  features — -999 as missing (cell 58: `X.replace(-999, np.nan)`), then the author's
             engineer_features as written (cell 57): wrapped delta phi of tau–lepton and
             MET–lepton, longitudinal momenta of tau, lepton and leading jet, two pt sums,
             MET over sum Et; the five raw phi columns and the tau and lepton eta dropped.
  model    — the average of five LGBMClassifier (3000 trees, learning_rate 0.02, max_depth 9,
             subsample 0.9, min_child_samples 50, random_state 42, verbose -1), one per
             fold of StratifiedKFold(5, shuffle, random_state 42) over the rows it is
             trained on, each fitted on four folds with the Weight of its rows (cell 58);
             test probabilities are the mean of the five (cell 59).

Which model: the notebook writes four submissions. Cell 50 (one LightGBM, cell 43),
cells 59–60 (the five-fold average above) and cell 61, which overwrites submission.csv
with a constant "b" for every event. The constant is not a model; by 21.10/1 the last
submission of a model is carried over, the five-fold average of cells 58–60.

Weight: a column of the training table only, so the shared frame (E65, 12.10/12) leaves
it out of the features; here it is read back by EventId from training.zip and used
only as the fit weight, as the author uses it, never as a feature or at prediction.

Seeds: both seeds of the model (the folds and the boosters) are the author's 42 and
take the run's model seed through random_state. subsample 0.9 without bagging_freq
draws no bags in LightGBM, as in the author's run; the booster seed alone moves little.

Not carried over: printing and describing the data (cells 0, 2, 3, 5, 7, 25), the
author's 80/20 validation split and the twelve exploratory LightGBM fits on it, each
scored by AMS over a threshold grid (cells 6, 8–24, 36–43, 51–56, the fit in cell 57),
the per-jet-group models (cells 26–35), the out-of-fold AMS and its threshold (cell 58,
after the fits), the test file and the submissions (cells 44–50, 59 after the average,
60, 61). The Class threshold 0.05 of cell 59 is a submission detail; churn takes the
label at the class share (20.10/5).

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
ROC AUC (the competition's AMS needs Weight on the scored rows; the author prints AMS
and ROC AUC on his own split), predictions are labels at the training part's class
share (20.10/5).

Data: the competition's training frame as check-data built it (E65), Label coded 1/0
("s" = 1, as in cell 4), plus Weight joined by EventId, cached as
<data_dir>/frame.parquet on first load.
"""

import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin, clone
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "chaithanyaks/higgs-boson"
COMPETITION = "higgs-boson"
TASK = "binary"
TARGET = "Label"
WEIGHT = "Weight"
METRIC = "roc_auc"
MSS_COLUMNS = ("DER_mass_MMC", "DER_mass_transverse_met_lep", "DER_mass_vis")  # 20.10/4
# The boosters are cloned inside the fold average; their settings are reached by path.
MODEL_PARAMS = ("model__estimator__max_depth", "model__estimator__min_child_samples")
SPLIT_SEED = kaggle.SPLIT_SEED
AUTHOR_SEED = 42

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))


def engineer_features(data: pd.DataFrame) -> pd.DataFrame:
    data = data.copy()

    def delta_phi(phi1: pd.Series, phi2: pd.Series) -> pd.Series:
        diff = phi1 - phi2
        return np.abs((diff + np.pi) % (2 * np.pi) - np.pi)

    data['delta_phi_tau_lep'] = delta_phi(data['PRI_tau_phi'], data['PRI_lep_phi'])
    data['delta_phi_met_lep'] = delta_phi(data['PRI_met_phi'], data['PRI_lep_phi'])
    data['tau_pz'] = data['PRI_tau_pt'] * np.sinh(data['PRI_tau_eta'])
    data['lep_pz'] = data['PRI_lep_pt'] * np.sinh(data['PRI_lep_eta'])
    data['jet_leading_pz'] = data['PRI_jet_leading_pt'] * np.sinh(data['PRI_jet_leading_eta'])
    data['tau_lep_pt_sum'] = data['PRI_tau_pt'] + data['PRI_lep_pt']
    data['tau_jet_pt_sum'] = data['PRI_tau_pt'] + data['PRI_jet_leading_pt']
    data['met_to_total_pt'] = data['PRI_met'] / (data['PRI_met_sumet'] + 1e-5)
    phi_cols_to_drop = ['PRI_tau_phi', 'PRI_lep_phi', 'PRI_met_phi',
                        'PRI_jet_leading_phi', 'PRI_jet_subleading_phi']
    data = data.drop(columns=[c for c in phi_cols_to_drop if c in data.columns])
    data = data.drop(columns=['PRI_tau_eta', 'PRI_lep_eta'])
    return data


class AuthorFeatures(BaseEstimator, TransformerMixin):
    """Cells 4, 57, 58: EventId dropped, -999 as missing, the author's features."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorFeatures":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return engineer_features(X.drop(columns=['EventId']).replace(-999, np.nan))


class FoldAverage(ClassifierMixin, BaseEstimator):
    """Cells 58–59: one model per stratified fold, test probabilities averaged."""

    def __init__(self, estimator: Any = None, n_splits: int = 5, random_state: int = AUTHOR_SEED) -> None:
        self.estimator = estimator
        self.n_splits = n_splits
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y: Any, sample_weight: Any = None) -> "FoldAverage":
        y = pd.Series(np.asarray(y))
        w = pd.Series(np.ones(len(y)) if sample_weight is None else np.asarray(sample_weight))
        self.classes_ = np.unique(y)
        skf = StratifiedKFold(n_splits=self.n_splits, shuffle=True, random_state=self.random_state)
        self.models_ = []
        for train_idx, _ in skf.split(X, y):
            model = clone(self.estimator)
            model.fit(X.iloc[train_idx], y.iloc[train_idx], sample_weight=w.iloc[train_idx])
            self.models_.append(model)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        positive = np.zeros(len(X))
        for model in self.models_:
            positive += model.predict_proba(X)[:, 1]
        positive /= len(self.models_)
        return np.column_stack([1 - positive, positive])

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.classes_[(self.predict_proba(X)[:, 1] >= 0.5).astype(int)]


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    frame[TARGET] = (frame[TARGET] == "s").astype(int)
    raw = Path(kaggle.frame_cli.DATA_DIR) / COMPETITION / "data" / "training.zip"
    weights = pd.read_csv(raw, usecols=["EventId", WEIGHT]).set_index("EventId")[WEIGHT]
    frame[WEIGHT] = frame["EventId"].map(weights)
    if frame[WEIGHT].isna().any():
        raise ValueError("an EventId of the frame has no Weight in training.zip")
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    booster = LGBMClassifier(n_estimators=3000, learning_rate=0.02, max_depth=9, subsample=0.9,
                             min_child_samples=50, random_state=AUTHOR_SEED, verbose=-1,
                             n_jobs=N_JOBS)
    return Pipeline([("features", AuthorFeatures()), ("model", FoldAverage(booster))])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    features = frame.drop(columns=[TARGET, WEIGHT])
    pipeline.fit(features.loc[~test], frame.loc[~test, TARGET],
                 model__sample_weight=frame.loc[~test, WEIGHT].to_numpy())
    probabilities = pipeline.predict_proba(features.loc[test])[:, 1]
    metric = roc_auc_score(frame.loc[test, TARGET], probabilities)
    labels = kaggle.labels_at_share(probabilities, float(frame.loc[~test, TARGET].mean()))
    return RunResult(float(metric), frame.index[test].to_numpy(), np.asarray(labels))
