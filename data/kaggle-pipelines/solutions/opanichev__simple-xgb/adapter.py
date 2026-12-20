"""CES adapter: Kaggle kernel opanichev/simple-xgb (E70, 03.11.2026).

mercedes-benz-greener-manufacturing: the time a car spends on the test bench. The
kernel's script re-expressed as a scikit-learn Pipeline; the script itself is not
executed. Line numbers are those of simple-xgb.py.

  features — every column of the test table with a single value on the training rows
             dropped (l. 30–37); first and second character of X0 and X2 as new columns,
             'empty' for a one-letter value (l. 39–50); each text column label encoded
             over the training and test values together (l. 52–58). Like the author's
             encoder it sees every row at once, the training part first (`first_part`
             rows; the constant columns are judged on those rows only). ID stays a
             feature, as in the author's matrices.
  model    — PCA and FastICA, 12 components each, fitted on the training rows and
             appended as pca_i, ica_i in the author's interleaved order (l. 60–79);
             XGBoost (xgb.train, reg:linear, eta 0.005, max_depth 4, subsample 0.95,
             base_score the training mean; n_trees and silent are passed as the author
             passes them and ignored by xgboost) on 15 ShuffleSplit folds (test_size 0.19),
             each up to 1000 rounds with early stopping after 50 on the author's R²
             metric of the fold's own validation rows, maximised (l. 92–128); one more
             model of 700 rounds on all training rows (l. 132–137); the prediction is
             the mean of the 16 models' test predictions (l. 139–146).

The author's random_seed 0 seeds ShuffleSplit, PCA and FastICA, and xgboost's default
seed is 0; here the run's model seed is given to all four (xgboost's `seed`), so at
seed 0 the adapter is the author's run. Not carried over: printing of shapes, fold
scores and the mean R² (l. 34, 87–88, 112, 125, 130), the submission file (l. 143–146).
Today's pandas reads text as its string type, which the author's `dtype == 'object'`
test does not catch; the text columns are made object first, as pandas read them in
2017; xgboost 3.4.1 takes the evaluation list by keyword only and the metric as
`custom_metric` (`feval` is gone); `reg:linear` it still takes. A booster stopped early
predicts with every tree it built, the 50 rounds after the best one included, as the
author's did. The same patches go to the original in the E71 check (20.10/7).

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric R²
(the competition's), predictions are times.
"""

import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin
from sklearn.decomposition import PCA, FastICA
from sklearn.metrics import r2_score
from sklearn.model_selection import ShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "opanichev/simple-xgb"
COMPETITION = "mercedes-benz-greener-manufacturing"
TASK = "regression"
TARGET = "y"
METRIC = "r2"
MSS_COLUMNS = ("X0", "X127", "X314")  # 20.10/4
# The xgboost settings live in the wrapper's params; mpfi moves them by name (PPS).
MODEL_PARAMS = ("max_depth", "eta")
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))


def xgb_r2_score(preds: np.ndarray, dtrain: xgb.DMatrix) -> tuple[str, float]:
    labels = dtrain.get_label()
    return 'r2', r2_score(labels, preds)


class AuthorFeatures(BaseEstimator, TransformerMixin):
    """Lines 30–58 over every row; constant columns judged on the first `first_part` rows."""

    def __init__(self, first_part: int = 0) -> None:
        self.first_part = first_part

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorFeatures":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.astype({c: object for c in X.columns if pd.api.types.is_string_dtype(X[c])})
        train = df.iloc[:self.first_part or len(df)]
        cols_to_remove = [c for c in df.columns if len(train[c].unique()) == 1]
        df = df.drop(cols_to_remove, axis=1)
        df['X0_0'] = df['X0'].apply(lambda x: x[0])
        df['X0_1'] = df['X0'].apply(lambda x: x[1] if len(x) > 1 else 'empty')
        df['X2_0'] = df['X2'].apply(lambda x: x[0])
        df['X2_1'] = df['X2'].apply(lambda x: x[1] if len(x) > 1 else 'empty')
        df = df.astype({c: object for c in df.columns if pd.api.types.is_string_dtype(df[c])})
        for c in df.columns:
            if df[c].dtype == 'object':
                lbl = LabelEncoder()
                lbl.fit(list(df[c].values))
                df[c] = lbl.transform(list(df[c].values))
        return df


class AuthorXGB(RegressorMixin, BaseEstimator):
    """Lines 60–146: PCA/ICA columns, 15 early-stopped boosters and one of 700 rounds, averaged."""

    def __init__(self, n_comp: int = 12, n_splits: int = 15, test_size: float = 0.19,
                 max_depth: int = 4, eta: float = 0.005, subsample: float = 0.95,
                 random_state: int = 0) -> None:
        self.n_comp = n_comp
        self.n_splits = n_splits
        self.test_size = test_size
        self.max_depth = max_depth
        self.eta = eta
        self.subsample = subsample
        self.random_state = random_state

    def _decomposed(self, X: pd.DataFrame) -> np.ndarray:
        df = X.copy()
        pca, ica = self.pca_.transform(X), self.ica_.transform(X)
        for i in range(1, self.n_comp + 1):
            df['pca_' + str(i)] = pca[:, i - 1]
            df['ica_' + str(i)] = ica[:, i - 1]
        return np.array(df)

    def fit(self, X: pd.DataFrame, y: Any) -> "AuthorXGB":
        self.pca_ = PCA(n_components=self.n_comp, random_state=self.random_state).fit(X)
        self.ica_ = FastICA(n_components=self.n_comp, random_state=self.random_state).fit(X)
        X_aug = self._decomposed(X)
        y = np.asarray(y)
        params: dict[str, Any] = {
            'n_trees': 500, 'objective': 'reg:linear', 'eta': self.eta,
            'max_depth': self.max_depth, 'subsample': self.subsample,
            'base_score': np.mean(y), 'silent': 1, 'seed': self.random_state,
            'nthread': N_JOBS,
        }
        self.models_ = []
        cv = ShuffleSplit(n_splits=self.n_splits, test_size=self.test_size,
                          random_state=self.random_state)
        for train_index, test_index in cv.split(X_aug):
            d_train = xgb.DMatrix(X_aug[train_index], label=y[train_index])
            d_valid = xgb.DMatrix(X_aug[test_index], label=y[test_index])
            watchlist = [(d_train, 'train'), (d_valid, 'valid')]
            self.models_.append(xgb.train(params, d_train, 1000, evals=watchlist, early_stopping_rounds=50,
                                          custom_metric=xgb_r2_score, maximize=True, verbose_eval=False))
        d_train = xgb.DMatrix(X_aug, label=y)
        self.models_.append(xgb.train(params, d_train, 700, evals=[(d_train, 'train')],
                                      custom_metric=xgb_r2_score, maximize=True, verbose_eval=False))
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        d_test = xgb.DMatrix(self._decomposed(X))
        folds = np.array([m.predict(d_test) for m in self.models_[:-1]]).T
        full = self.models_[-1].predict(d_test)
        return np.mean(np.concatenate((folds, full.reshape((len(full), 1))), axis=1), axis=1)


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    return Pipeline([("features", AuthorFeatures()), ("model", AuthorXGB())])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    train, held = frame.loc[~test], frame.loc[test]
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    if "features" in pipeline.named_steps:
        pipeline.set_params(features__first_part=len(train))
    prepare, model = pipeline[:-1], pipeline.steps[-1][1]
    features = prepare.fit_transform(pd.concat([train, held]).drop(columns=[TARGET]))
    model.fit(features.iloc[:len(train)], train[TARGET].to_numpy())
    predicted = model.predict(features.iloc[len(train):])
    return RunResult(float(r2_score(held[TARGET], predicted)), held.index.to_numpy(), predicted)
