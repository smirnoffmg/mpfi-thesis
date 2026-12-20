"""CES adapter: Kaggle kernel phamhuyen286/prudential-life-insurance-risk-prediction (E70).

prudential-life-insurance-assessment: the risk class (1–8) of a life insurance applicant.
The notebook's XGBoost regression with optimized rounding re-expressed as a
scikit-learn Pipeline; the notebook is not executed. Cell numbers are those of the .ipynb.

  select — fitted on the training part (cells 1, 3–8, 14–19, 23–24): the Id is the index,
           not a feature (cell 1); every column with a gap in the training part is
           dropped (cells 5–7 and 15 drop both the >90 % and the ≤90 % groups);
           Product_Info_2 is label encoded for the correlation only (cell 17); the
           features are the remaining columns whose Pearson correlation with Response
           exceeds 0.1 in absolute value (cell 19), in the order of the table, taken from
           the raw table (cell 19 indexes `df`, not the encoded copy) and without
           Response (cell 24). The selection reads the training part's target, which
           02.11 (c) admits.
  model  — five-fold StratifiedKFold (shuffle, random_state SEED) over the training part;
           in every fold xgb.train (reg:squarederror, eta 0.05, max_depth 5,
           subsample 0.8, colsample_bytree 0.7, min_child_weight 1, gamma 0.1,
           lambda 1, alpha 0, seed SEED, up to 2000 rounds, stopping after 50 on the
           fold's validation RMSE), out-of-fold predictions with
           iteration_range=(0, best_iteration) (cell 27, the author's off-by-one kept);
           the OptimizedRounder of cell 26 fitted on all out-of-fold predictions
           (cell 28): Nelder-Mead on 1 − QWK from the mean of the fixed guesses and
           OOF deciles, falling back to the fixed guesses 0.5…6.5 when the optimizer
           reports no success, as the author's class does.
  holdout — the author never predicts a test table: the lines that would (`X_test`,
           `dtest`, `test_preds`, cells 24 and 27) are commented out. The holdout gets
           what those lines set up: the mean of the five fold boosters' predictions
           (each at its iteration_range, summed as `test_preds += p / N_SPLITS`) cut by
           the final rounder's thresholds. The same lines are the output patch of the
           E71 original (original-env/patches.md).

The author's SEED (42) seeds both the folds and xgboost; here the run's model seed does.
Not carried over: EDA, gap tables and heatmaps (cells 0, 2–4, 9–13, 16, 18, 20–21), the
copy written to filtered_data.csv (cell 22), the per-fold rounders that only print a fold
QWK (cell 27) and the prints.

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
quadratic weighted kappa (the competition's), predictions are the classes.
"""

import os
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.optimize import minimize
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin
from sklearn.metrics import cohen_kappa_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "phamhuyen286/prudential-life-insurance-risk-prediction"
COMPETITION = "prudential-life-insurance-assessment"
TASK = "ordinal"
TARGET = "Response"
METRIC = "quadratic_kappa"
MSS_COLUMNS = ("BMI", "Wt", "Medical_History_15")  # 20.10/4
# The booster settings live inside the fold wrapper; mpfi moves them by name (PPS).
MODEL_PARAMS = ("max_depth", "min_child_weight")
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))
N_SPLITS = 5


def quadratic_weighted_kappa(y_true: Any, y_pred: Any) -> float:
    return float(cohen_kappa_score(y_true, y_pred, weights="quadratic"))


class OptimizedRounder:
    """Cell 26, as written."""

    def __init__(self) -> None:
        self.coef_: np.ndarray | None = None
        self.init_thresholds_ = [0.5, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5]

    def _kappa_loss(self, thresholds: Any, predictions: Any, true_values: Any) -> float:
        preds_int = self._apply_thresholds(predictions, thresholds)
        return -quadratic_weighted_kappa(true_values, preds_int)

    def _apply_thresholds(self, predictions: Any, thresholds: Any) -> np.ndarray:
        sorted_thresholds = np.sort(thresholds)
        preds_int = pd.cut(predictions,
                           bins=[-np.inf] + list(sorted_thresholds) + [np.inf],
                           labels=list(range(1, len(sorted_thresholds) + 2)),
                           right=False)
        return preds_int.astype(int)

    def fit(self, predictions: Any, true_values: Any) -> None:
        predictions = np.array(predictions)
        true_values = np.array(true_values)
        loss_partial = partial(self._kappa_loss, predictions=predictions, true_values=true_values)
        pred_quantiles = np.quantile(predictions, np.linspace(0, 1, 10))[1:-1]
        initial_guess = np.mean([self.init_thresholds_, pred_quantiles[:7]], axis=0)
        result = minimize(loss_partial, initial_guess, method='Nelder-Mead',
                          options={'maxiter': 1000, 'fatol': 1e-7})
        if result.success:
            self.coef_ = np.sort(result.x)
        else:
            self.coef_ = np.sort(self.init_thresholds_)

    def predict(self, predictions: Any) -> np.ndarray:
        if self.coef_ is None:
            raise ValueError("Optimizer has not been fitted yet.")
        return self._apply_thresholds(predictions, self.coef_)


class CorrelationSelect(BaseEstimator, TransformerMixin):
    """Cells 3–19: gap-free columns of the training part with |corr(Response)| > 0.1."""

    def fit(self, X: pd.DataFrame, y: Any) -> "CorrelationSelect":
        df = X.assign(**{TARGET: np.asarray(y)})
        df_nan = (df.isnull().sum().sort_values(ascending=False) / df.shape[0]) * 100
        data_cleaned = df.drop(df_nan[df_nan > 0].index, axis=1)
        if 'Product_Info_2' in data_cleaned:
            data_cleaned['Product_Info_2'] = LabelEncoder().fit_transform(data_cleaned['Product_Info_2'])
        data_corr = data_cleaned.corr()
        filtered = data_corr[(data_corr[TARGET] > 0.1) | (data_corr[TARGET] < -0.1)][TARGET].index
        self.features_ = [c for c in filtered if c != TARGET]
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return X[self.features_]


class FoldXGBRounder(RegressorMixin, BaseEstimator):
    """Cells 26–28: five fold boosters, their mean on new rows, the OOF-fitted rounder."""

    def __init__(self, random_state: int = 42, max_depth: int = 5,
                 min_child_weight: float = 1) -> None:
        self.random_state = random_state
        self.max_depth = max_depth
        self.min_child_weight = min_child_weight

    def _params(self) -> dict[str, Any]:
        return {
            'objective': 'reg:squarederror', 'eval_metric': 'rmse', 'eta': 0.05,
            'max_depth': self.max_depth, 'subsample': 0.8, 'colsample_bytree': 0.7,
            'min_child_weight': self.min_child_weight, 'gamma': 0.1, 'lambda': 1, 'alpha': 0,
            'seed': self.random_state, 'nthread': N_JOBS,
        }

    def fit(self, X: pd.DataFrame, y: Any) -> "FoldXGBRounder":
        y = pd.Series(np.asarray(y), index=X.index)
        skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=self.random_state)
        oof_preds = np.zeros(len(X))
        self.models_ = []
        for train_idx, val_idx in skf.split(X, y):
            dtrain = xgb.DMatrix(X.iloc[train_idx], label=y.iloc[train_idx])
            dval = xgb.DMatrix(X.iloc[val_idx], label=y.iloc[val_idx])
            model = xgb.train(self._params(), dtrain, num_boost_round=2000,
                              evals=[(dtrain, 'train'), (dval, 'val')],
                              early_stopping_rounds=50, verbose_eval=False)
            oof_preds[val_idx] = model.predict(dval, iteration_range=(0, model.best_iteration))
            self.models_.append(model)
        self.rounder_ = OptimizedRounder()
        self.rounder_.fit(oof_preds, y)
        return self

    def predict_continuous(self, X: pd.DataFrame) -> np.ndarray:
        dtest = xgb.DMatrix(X)
        test_preds = np.zeros(len(X))
        for model in self.models_:
            test_preds += model.predict(dtest, iteration_range=(0, model.best_iteration)) / N_SPLITS
        return test_preds

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return np.asarray(self.rounder_.predict(self.predict_continuous(X)))


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    return Pipeline([("select", CorrelationSelect()), ("model", FoldXGBRounder())])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    features = frame.drop(columns=["Id", TARGET])
    pipeline.fit(features.loc[~test], frame.loc[~test, TARGET])
    predicted = pipeline.predict(features.loc[test])
    metric = cohen_kappa_score(frame.loc[test, TARGET], predicted, weights="quadratic")
    return RunResult(float(metric), frame.index[test].to_numpy(), predicted)
