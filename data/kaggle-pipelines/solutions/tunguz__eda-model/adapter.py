"""CES adapter: Kaggle kernel tunguz/eda-model (E70, queue order 542).

costa-rican-household-poverty-prediction: the poverty level of a household, scored on
heads of household. The notebook's model re-expressed as a scikit-learn Pipeline; the
notebook is not executed. Cell numbers are those of eda-model.ipynb.

  encode   — every column but Id and Target (cell 22: columns[1:-1]); the text columns
             (idhogar, dependency, edjefe, edjefa: object dtype in the author's pandas)
             label encoded as strings with a LabelEncoder fitted on train and test rows
             together (cell 27). Like the author's concatenation, the step sees every row
             at once: the training part first, then the holdout.
  model    — the 0.5/0.5 average of two class-probability models, argmax + 1 (cell 35):
             LightGBM multiclass (gbdt, max_depth 5, 31 leaves, lr 0.05,
             feature_fraction 0.9, bagging_fraction 0.6 every 5 rounds, lambda_l2 1,
             500 rounds; cells 29–32), fitted on the features as float and predicting on
             them as they are, and xgboost multi:softprob (lr 0.1, max_depth 5,
             min_child_weight 1, subsample 0.9, colsample_bytree 0.84, 500 rounds;
             cell 33) on the feature matrix as float. Both are fitted on every training
             row (all members of a household), target − 1 (cell 25).

Seeds: the author fixes xgboost's seed (44) and leaves LightGBM on its library default
seeds; here both take the run's seed (library default seed replaced by the run seed).
Threads: the author's num_threads 6 and xgboost's unset nthread become CES_N_JOBS.
The params the author passes to xgb.train that it does not use (n_estimators, silent,
verbose, scale_pos_weight with multi:softprob, eval_metric without evals) are passed as
written; verbose_eval of lgb.train is gone in LightGBM 4 and had nothing to print.

Not carried over: EDA, shapes, describe, histogram and value counts (cells 3–20, 23,
34, 38), the submission file (cells 36–37).

Evaluation: the competition's holdout is a fifth of the households, whole (20.10/9);
macro F1 and predictions on its heads of household, as the competition scores them.
"""

import os
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.metrics import f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "tunguz/eda-model"
COMPETITION = "costa-rican-household-poverty-prediction"
TASK = "ordinal"
TARGET = "Target"
GROUP = "idhogar"
METRIC = "macro_f1"
MSS_COLUMNS = ("meaneduc", "SQBmeaned", "SQBdependency")  # 20.10/4, group key excluded
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))

LGB_PARAMS = {
    'boosting_type': 'gbdt',
    'objective': 'multiclass',
    'metric': 'multi_logloss',
    'max_depth': 5,
    'num_leaves': 31,
    'learning_rate': 0.05,
    'feature_fraction': 0.9,
    'bagging_fraction': 0.6,
    'bagging_freq': 5,
    'verbose': -1,
    'lambda_l2': 1.0,
    'min_gain_to_split': 0,
}
XGB_PARAMS = {
    'learning_rate': 0.1,
    'n_estimators': 1000,
    'max_depth': 5,
    'min_child_weight': 1,
    'gamma': 0,
    'subsample': 0.9,
    'colsample_bytree': 0.84,
    'objective': 'multi:softprob',
    'scale_pos_weight': 1,
    'eval_metric': 'merror',
    'silent': 1,
    'verbose': False,
    'num_class': 4,
}


def _is_text(column: pd.Series) -> bool:
    return column.dtype == object or pd.api.types.is_string_dtype(column)


class TrainTestLabelEncoder(BaseEstimator, TransformerMixin):
    """Cells 22 and 27 over every row given: text columns as LabelEncoder codes."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "TrainTestLabelEncoder":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = X.drop(columns=["Id"])
        for col in [c for c in out.columns if _is_text(out[c])]:
            # object first, so a missing value becomes 'nan' as in the author's pandas
            values = out[col].astype(object).astype(str)
            out[col] = LabelEncoder().fit(values).transform(values)
        return out


class LgbXgbBlend(ClassifierMixin, BaseEstimator):
    """Cells 29–35: the mean of LightGBM's and xgboost's class probabilities."""

    def __init__(self, num_boost_round: int = 500, random_state: int = 0) -> None:
        self.num_boost_round = num_boost_round
        self.random_state = random_state

    def _lgb_params(self, n_classes: int) -> dict[str, Any]:
        return {**LGB_PARAMS, 'num_threads': N_JOBS, 'num_class': n_classes, 'seed': self.random_state}

    def _xgb_params(self) -> dict[str, Any]:
        return {**XGB_PARAMS, 'nthread': N_JOBS, 'seed': self.random_state}

    def fit(self, X: pd.DataFrame, y: Any) -> "LgbXgbBlend":
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        train = lgb.Dataset(X.astype('float'), y, feature_name="auto")
        self.lgb_ = lgb.train(self._lgb_params(len(self.classes_)), train,
                              num_boost_round=self.num_boost_round)
        d_train = xgb.DMatrix(X.values.astype('float'), y)
        self.xgb_ = xgb.train(self._xgb_params(), d_train, num_boost_round=self.num_boost_round,
                              verbose_eval=100)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        preds1 = self.lgb_.predict(X)
        xgb_pred = self.xgb_.predict(xgb.DMatrix(X.values.astype('float')))
        return 0.5 * preds1 + 0.5 * xgb_pred

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    return Pipeline([("encode", TrainTestLabelEncoder()), ("model", LgbXgbBlend())])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed, group=GROUP)
    train, held = frame.loc[~test], frame.loc[test]
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    prepare, model = pipeline[:-1], pipeline.steps[-1][1]
    features = prepare.fit_transform(pd.concat([train, held]).drop(columns=[TARGET]))
    fit_rows, held_rows = features.iloc[:len(train)], features.iloc[len(train):]
    model.fit(fit_rows, train[TARGET].to_numpy() - 1)
    heads = (held['parentesco1'] == 1).to_numpy()
    predicted = model.predict(held_rows[heads]) + 1
    metric = f1_score(held[TARGET].to_numpy()[heads], predicted, average='macro')
    return RunResult(float(metric), held.index[heads].to_numpy(), predicted)
