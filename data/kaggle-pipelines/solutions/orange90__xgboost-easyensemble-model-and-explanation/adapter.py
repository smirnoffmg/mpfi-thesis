"""CES adapter: Kaggle kernel orange90/xgboost-easyensemble-model-and-explanation (E70, 01.11.2026).

GiveMeSomeCredit: whether a borrower will be seriously delinquent within two years. The
notebook tries four models on its own 80/20 split and then writes one submission from a
fifth, which is carried over (21.10/1: the only submission). It is re-expressed as a
scikit-learn Pipeline; the notebook is not executed. Cell numbers are those of
xgboost-easyensemble-model-and-explanation.ipynb.

  frame — the training table read with index_col=0 (cell 4): the row number "Unnamed: 0"
          is the index, not a feature; the other ten columns go in as they are, gaps
          left to XGBoost (cell 65 fits on df_train without fillna).
  model — EasyEnsembleClassifier(n_estimators 50, random_state 42) over
          XGBClassifier().set_params(**param) (cells 37, 65): binary:logistic,
          max_depth 5, min_child_weight 10, eta 0.025, gamma 0.65, max_delta_step 1.8,
          subsample 0.8, colsample_bytree 0.4, eval_metric auc; each of the 50 members
          is a random undersampling of the majority class followed by its own booster,
          fitted on every training row (cell 65), scored by predict_proba (cells 66–67).

The author's param also carries 'num_boost_round': 391, which the scikit-learn API of
XGBoost does not read (it warns and keeps the default 100 trees, in his version as in
3.4); it is passed on as written. The base booster is unseeded, as the author left it:
the ensemble gives every member's sampler and booster a seed drawn from its own
random_state, so the run's model seed reaches both through the ensemble (the author's
seed is 42). imbalanced-learn renamed base_estimator to estimator (0.10); the same
object is passed under the new name.

Not carried over: EDA, describe and plots (cells 4–6, 17, 22, 28, 34, 42), the commented
SMOTE (cell 12), models 1–4 on the author's 80/20 split (cells 15, 20–42: default and
weighted XGBoost, XGBoost on SMOTE rows, EasyEnsemble of default boosters on gaps filled
with 0) — no submission uses them; feature importances and the SHAP explanation of
model 4 (cells 48–59), which only explain it; the submission file (cells 68–70).

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
ROC AUC, predictions are labels at the training part's class share (20.10/5).
"""

import os
from pathlib import Path

import pandas as pd
import xgboost as xgb
from imblearn.ensemble import EasyEnsembleClassifier
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "orange90/xgboost-easyensemble-model-and-explanation"
COMPETITION = "GiveMeSomeCredit"
TASK = "binary"
TARGET = "SeriousDlqin2yrs"
METRIC = "roc_auc"
MSS_COLUMNS = (  # 20.10/4
    "RevolvingUtilizationOfUnsecuredLines",
    "NumberOfTimes90DaysLate",
    "NumberOfTime30-59DaysPastDueNotWorse",
)
# The boosters sit inside the ensemble; mpfi moves their settings by path (PPS).
MODEL_PARAMS = ("estimator__max_depth", "estimator__min_child_weight")
SPLIT_SEED = kaggle.SPLIT_SEED
ID = "Unnamed: 0"
AUTHOR_SEED = 42

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))
PARAM = {
    'min_child_weight': 10.0,
    'objective': 'binary:logistic',
    'max_depth': 5,
    'eval_metric': 'auc',
    'max_delta_step': 1.8,
    'colsample_bytree': 0.4,
    'subsample': 0.8,
    'eta': 0.025,
    'gamma': 0.65,
    'num_boost_round': 391,
}


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    booster = xgb.XGBClassifier(n_jobs=N_JOBS).set_params(**PARAM)
    return Pipeline([("model", EasyEnsembleClassifier(n_estimators=50, random_state=AUTHOR_SEED,
                                                      estimator=booster))])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    features = frame.drop(columns=[ID, TARGET])
    pipeline.fit(features.loc[~test], frame.loc[~test, TARGET])
    probabilities = pipeline.predict_proba(features.loc[test])[:, 1]
    metric = roc_auc_score(frame.loc[test, TARGET], probabilities)
    labels = kaggle.labels_at_share(probabilities, float(frame.loc[~test, TARGET].mean()))
    return RunResult(float(metric), frame.index[test].to_numpy(), labels)
