"""CES adapter: Kaggle kernel idrisq0/higgsbozon-lightgbm (E70).

higgs-boson: whether an event is a Higgs boson decay (signal, Label "s") or background.
The notebook's model re-expressed as a scikit-learn Pipeline; the notebook is not
executed. Cell numbers are those of higgsbozon-lightgbm.ipynb.

  features — -999.0 replaced by NaN in every column (cell 8); the author's physics
             features (cells 9–10): DER_mass_transverse_met_lep recomputed from lepton
             and MET (overwriting the competition's column of that name), ΔR of leading
             jet and lepton, two pt ratios, log1p of five pt columns with gaps as 0, and
             the pt sum; EventId and Weight are not features (cell 12).
  model    — an Optuna study of 30 trials (cell 14) maximising the mean weighted ROC AUC
             of a 5-fold StratifiedKFold (shuffle, random_state 42) over LGBMClassifier
             (gbdt, binary, metric auc, 2000 trees, seed 42) with learning_rate,
             num_leaves, lambda_l1, lambda_l2, feature_fraction, bagging_fraction,
             bagging_freq and min_child_samples drawn from the author's ranges; each fold
             fitted with sample_weight = Weight and stopped after 100 rounds without a
             better weighted AUC on the fold's validation rows. Then the best parameters
             refitted the same way on the same 5 folds (cell 16) and the five models'
             signal probabilities averaged (cell 18).

Weight is a training-only column (12.10/12): the competition's test has none and it is
never a feature. The author uses it only as fit and early-stopping weights on rows of
the training part, which decision 02.11 (c) keeps as written; it is joined to the frame
by EventId and taken out of the features in `run`. The holdout's Weight is not used.

The author's study has no sampler seed, so his own runs differ; here the run's model
seed seeds the TPE sampler (decision 01.11 (a)), as in artem2121/molecules. The author's
fixed seeds (LightGBM seed 42, folds 42) are kept. n_jobs -1 of the author becomes
CES_N_JOBS threads; the E71 original runs with the same number (OMP_NUM_THREADS).

Not carried over: listing input files and printing data (cells 1, 4, 6, 8, 12), the
per-fold AMS threshold search (cell 16) — it sets only the 's'/'b' Class of the
submission, not the probabilities —, feature importance and its plot (cells 16, 18), and
the submission file (cell 20).

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
ROC AUC (the competition's AMS needs the holdout's Weight, which is not a feature; the
author's own score is weighted AUC on his folds), predictions are labels at the
training part's class share (20.10/5).

Data: the competition's training frame as check-data built it (E65), Label coded 1/0,
Weight joined from training.zip by EventId, cached as <data_dir>/frame.parquet on first load.
"""

import os
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import optuna
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "idrisq0/higgsbozon-lightgbm"
COMPETITION = "higgs-boson"
TASK = "binary"
TARGET = "Label"
WEIGHT = "Weight"
METRIC = "roc_auc"
MSS_COLUMNS = ("DER_mass_MMC", "DER_mass_transverse_met_lep", "DER_mass_vis")  # 20.10/4
# The trial count and fold count live inside the wrapper; mpfi moves them by name (PPS).
MODEL_PARAMS = ("n_trials", "n_splits")
SPLIT_SEED = kaggle.SPLIT_SEED
AUTHOR_SEED = 42

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))

LOG_COLUMNS = ['PRI_tau_pt', 'PRI_lep_pt', 'PRI_met', 'PRI_jet_leading_pt', 'PRI_jet_subleading_pt']


def delta_phi(phi1: pd.Series, phi2: pd.Series) -> pd.Series:
    dphi = phi1 - phi2
    dphi[dphi > np.pi] -= 2 * np.pi
    dphi[dphi < -np.pi] += 2 * np.pi
    return dphi


def create_physics_features(df: pd.DataFrame) -> pd.DataFrame:
    new_df = df.copy()
    new_df['DER_mass_transverse_met_lep'] = np.sqrt(
        2 * new_df['PRI_lep_pt'] * new_df['PRI_met'] * (1 - np.cos(delta_phi(new_df['PRI_lep_phi'], new_df['PRI_met_phi'])))
    )
    new_df['DER_delta_R_jet_lep'] = np.sqrt(
        (new_df['PRI_jet_leading_eta'] - new_df['PRI_lep_eta'])**2 +
        delta_phi(new_df['PRI_jet_leading_phi'], new_df['PRI_lep_phi'])**2
    )
    new_df['DER_pt_ratio_lep_jet'] = new_df['PRI_lep_pt'] / new_df['PRI_jet_leading_pt']
    new_df['DER_pt_ratio_lep_met'] = new_df['PRI_lep_pt'] / (new_df['PRI_met'] + 1e-6)
    for col in LOG_COLUMNS:
        if col in new_df.columns:
            new_df[f'LOG_{col}'] = np.log1p(new_df[col].fillna(0))
    new_df['DER_pt_sum_lep_jet_met'] = new_df['PRI_lep_pt'] + new_df['PRI_jet_leading_pt'] + new_df['PRI_met']
    return new_df


class PhysicsFeatures(BaseEstimator, TransformerMixin):
    """Cells 8–12: gaps as NaN, the author's physics features, identifiers out."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "PhysicsFeatures":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = create_physics_features(X.replace(-999.0, np.nan))
        return df[[c for c in df.columns if c not in ['EventId', WEIGHT, TARGET]]]


def _lgbm_params(base: dict[str, Any]) -> dict[str, Any]:
    return {**base, 'objective': 'binary', 'metric': 'auc', 'n_estimators': 2000, 'verbosity': -1,
            'n_jobs': N_JOBS, 'seed': AUTHOR_SEED, 'boosting_type': 'gbdt'}


class OptunaFoldLGBM(ClassifierMixin, BaseEstimator):
    """Cells 14–18: the study over weighted 5-fold AUC, then the best parameters on the same folds."""

    def __init__(self, n_trials: int = 30, n_splits: int = 5, stopping_rounds: int = 100,
                 random_state: int = 0) -> None:
        self.n_trials = n_trials
        self.n_splits = n_splits
        self.stopping_rounds = stopping_rounds
        self.random_state = random_state

    def _fold_model(self, params: dict[str, Any], X: pd.DataFrame, y: pd.Series, weights: pd.Series,
                    train_idx: np.ndarray, val_idx: np.ndarray) -> lgb.LGBMClassifier:
        model = lgb.LGBMClassifier(**params)
        model.fit(X.iloc[train_idx], y.iloc[train_idx], sample_weight=weights.iloc[train_idx],
                  eval_set=[(X.iloc[val_idx], y.iloc[val_idx])],
                  eval_sample_weight=[weights.iloc[val_idx]],
                  callbacks=[lgb.early_stopping(self.stopping_rounds, verbose=False)])
        return model

    def fit(self, X: pd.DataFrame, y: Any, sample_weight: Any = None) -> "OptunaFoldLGBM":
        y = pd.Series(np.asarray(y), index=X.index)
        weights = pd.Series(np.asarray(sample_weight), index=X.index)
        self.classes_ = np.unique(y)

        def objective(trial: optuna.Trial) -> float:
            params = _lgbm_params({
                'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.1),
                'num_leaves': trial.suggest_int('num_leaves', 20, 150),
                'lambda_l1': trial.suggest_float('lambda_l1', 1e-8, 10.0, log=True),
                'lambda_l2': trial.suggest_float('lambda_l2', 1e-8, 10.0, log=True),
                'feature_fraction': trial.suggest_float('feature_fraction', 0.7, 1.0),
                'bagging_fraction': trial.suggest_float('bagging_fraction', 0.7, 1.0),
                'bagging_freq': trial.suggest_int('bagging_freq', 1, 7),
                'min_child_samples': trial.suggest_int('min_child_samples', 5, 100),
            })
            kf = StratifiedKFold(n_splits=self.n_splits, shuffle=True, random_state=AUTHOR_SEED)
            cv_scores = []
            for train_idx, val_idx in kf.split(X, y):
                model = self._fold_model(params, X, y, weights, train_idx, val_idx)
                val_preds = model.predict_proba(X.iloc[val_idx])[:, 1]
                cv_scores.append(roc_auc_score(y.iloc[val_idx], val_preds, sample_weight=weights.iloc[val_idx]))
            return float(np.mean(cv_scores))

        optuna.logging.set_verbosity(optuna.logging.WARNING)
        study = optuna.create_study(direction='maximize',
                                    sampler=optuna.samplers.TPESampler(seed=self.random_state))
        study.optimize(objective, n_trials=self.n_trials)
        self.best_params_ = _lgbm_params(dict(study.best_params))
        kfold = StratifiedKFold(n_splits=self.n_splits, shuffle=True, random_state=AUTHOR_SEED)
        self.models_ = [self._fold_model(self.best_params_, X, y, weights, train_idx, val_idx)
                        for train_idx, val_idx in kfold.split(X, y)]
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        positive = np.mean([m.predict_proba(X)[:, 1] for m in self.models_], axis=0)
        return np.column_stack([1 - positive, positive])

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.classes_[(self.predict_proba(X)[:, 1] > 0.5).astype(int)]


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    raw = pd.read_csv(Path(kaggle.frame_cli.DATA_DIR) / COMPETITION / "data" / "training.zip",
                      usecols=['EventId', WEIGHT])
    frame = frame.merge(raw, on='EventId', how='left', validate='one_to_one')
    if frame[WEIGHT].isna().any():
        raise ValueError("an event of the frame has no Weight in training.zip")
    frame[TARGET] = (frame[TARGET] == "s").astype(int)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    return Pipeline([("features", PhysicsFeatures()), ("model", OptunaFoldLGBM())])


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
