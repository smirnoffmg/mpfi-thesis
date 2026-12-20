"""CES adapter: Kaggle kernel rupeshwadibhasme/lb-0-578-upgraded-from-stack-lgblasgbdt-kernal (E70, 04.11.2026).

mercedes-benz-greener-manufacturing: the time a car spends on the test bench. The
kernel's script re-expressed as a scikit-learn Pipeline; the script itself is not
executed. Line numbers are those of lb-0-578-upgraded-from-stack-lgblasgbdt-kernal.py.

  encode — text columns label-encoded over the training and test rows together
           (l. 61–66), then X1, X2, X3, X4, X5, X6, X8 one-hot over the concatenation and
           moved to the end (l. 68–80; X0 stays a label code), duplicate dummy names made
           unique (l. 83–97); like the author's concatenation it is fitted on every row
           at once, training part first.
  model  — two models averaged 0.70 / 0.30 (l. 382):
           * the stack (l. 285–353): 12 components each of TruncatedSVD, PCA, FastICA,
             GaussianRandomProjection (eps 0.1) and SparseRandomProjection fitted on the
             training part without ID and added to both parts (l. 100–135); the training
             rows shuffled (random_state 420, l. 286); out-of-fold predictions on 5
             unshuffled folds of GradientBoostingRegressor(1000 trees, max_features 0.95,
             lr 0.005, depth 4), Lasso(alpha 5) and LightGBM (lr 0.0045, bagging and
             feature fraction 0.95, max_bin 100, depth 3; l. 290–314), each refitted on
             all training rows for the test (l. 195–279); an xgboost meta-model (eta
             0.005, depth 2, reg:linear, base_score the training mean, 900 rounds) on the
             three out-of-fold columns (l. 318–353);
           * one xgboost model (eta 0.0045, depth 4, subsample 0.93, base_score the
             training mean, 1250 rounds; l. 360–378) on ID, the features and the five
             decompositions computed again, now with ID and over the columns the first
             call added (the author's frames were changed in place by l. 285, so the
             second call sees them and overwrites them);
           then the leaderboard-probed values of l. 390–424 replace the prediction of
           rows with those IDs (none of the 32 IDs is a row of the training table: they
           are Kaggle test rows, so on the holdout this step changes nothing).

Seeds (01.11 a): the author fixes 420 on the decompositions, 42 on LightGBM, xgboost and
Lasso and none on the gradient boosting; the run's model seed s is added to them (420+s,
42+s, s), so seed 0 is the author's run. The shuffle of l. 286 is a split and keeps 420.
Not transferred: the "magic" X0 target mean of l. 136–143 — it is merged into the frame,
but the stack's columns are taken from the test frame, which never gets it (l. 287), so
no model sees it; the unused xgb stacking function (l. 149–192); the printed scores; the
submission file.

Behaviour on today's libraries (20.10/7), the same as the E71 check gives the original:
strings are object columns, as pandas read them in 2017; column names are strings
(scikit-learn refuses mixed int/str names; the dummies are named by integer codes);
DataFrame.append is pd.concat. LightGBM 4.7 takes num_iterations 500 from the params
over num_rounds 800 and num_boost_round 800; FastICA whitens to unit variance.

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric R²
(the competition's), predictions are times.
"""

import os
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin, clone
from sklearn.decomposition import PCA, FastICA, TruncatedSVD
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import Lasso
from sklearn.metrics import r2_score
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder
from sklearn.random_projection import GaussianRandomProjection, SparseRandomProjection

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "rupeshwadibhasme/lb-0-578-upgraded-from-stack-lgblasgbdt-kernal"
COMPETITION = "mercedes-benz-greener-manufacturing"
TASK = "regression"
TARGET = "y"
METRIC = "r2"
MSS_COLUMNS = ("X0", "X127", "X314")  # 20.10/4
# The models live inside the wrapper; mpfi moves these by name (PPS).
MODEL_PARAMS = ("xgb_max_depth", "gb_max_depth")
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))
DUMMY_COLUMNS = ['X1', 'X2', 'X3', 'X4', 'X5', 'X6', 'X8']
N_COMP = 12
SHUFFLE_SEED = 420
LEAKS = {
    1: 71.34112, 12: 109.30903, 23: 115.21953, 28: 92.00675, 42: 87.73572, 43: 129.79876,
    45: 99.55671, 57: 116.02167, 3977: 132.08556, 88: 90.33211, 89: 130.55165, 93: 105.79792,
    94: 103.04672, 1001: 111.65212, 104: 92.37968, 72: 110.54742, 78: 125.28849, 105: 108.5069,
    110: 83.31692, 1004: 91.472, 1008: 106.71967, 1009: 108.21841, 973: 106.76189,
    8002: 95.84858, 8007: 87.44019, 1644: 99.14157, 337: 101.23135, 253: 115.93724,
    8416: 96.84773, 259: 93.33662, 262: 75.35182, 1652: 89.77625,
}


def _uniquify(columns: Any) -> list[str]:
    new_columns: list[Any] = []
    for item in columns:
        counter = 0
        newitem = item
        while newitem in new_columns:
            counter += 1
            newitem = "{}_{}".format(item, counter)
        new_columns.append(newitem)
    return [str(c) for c in new_columns]


class AuthorEncode(BaseEstimator, TransformerMixin):
    """l. 61–97 over every row at once, training part first."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorEncode":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.astype({c: object for c in X.columns if pd.api.types.is_string_dtype(X[c])})
        df = df.reset_index(drop=True)
        for c in df.columns:
            if df[c].dtype == 'object':
                df[c] = LabelEncoder().fit(list(df[c].values)).transform(list(df[c].values))
        for column in DUMMY_COLUMNS:
            temp = pd.get_dummies(pd.Series(df[column]))
            df = pd.concat([df, temp], axis=1)
            df = df.drop([column], axis=1)
        df.columns = _uniquify(df.columns)
        return df


def _decompositions(seed: int) -> dict[str, Any]:
    return {
        'tsvd': TruncatedSVD(n_components=N_COMP, random_state=seed),
        'pca': PCA(n_components=N_COMP, random_state=seed),
        'ica': FastICA(n_components=N_COMP, random_state=seed),
        'grp': GaussianRandomProjection(n_components=N_COMP, eps=0.1, random_state=seed),
        'srp': SparseRandomProjection(n_components=N_COMP, dense_output=True, random_state=seed),
    }


def _assign(frame: pd.DataFrame, results: dict[str, np.ndarray]) -> pd.DataFrame:
    frame = frame.copy()
    for i in range(1, N_COMP + 1):
        for name in ('tsvd', 'pca', 'ica', 'grp', 'srp'):
            frame[name + '_' + str(i)] = results[name][:, i - 1]
    return frame


def _fit_decompositions(frame: pd.DataFrame, col: list[str], seed: int) -> tuple[dict[str, Any], pd.DataFrame]:
    """l. 100–135 on the training part: fitted decompositions and the frame with their columns."""
    models = _decompositions(seed)
    results = {name: model.fit_transform(frame[col]) for name, model in models.items()}
    return models, _assign(frame, results)


def _add_decompositions(frame: pd.DataFrame, col: list[str], models: dict[str, Any]) -> pd.DataFrame:
    return _assign(frame, {name: model.transform(frame[col]) for name, model in models.items()})


def _lgb_params(seed: int) -> dict[str, Any]:
    return {
        'objective': 'regression', 'metric': 'rmse', 'boosting': 'gbdt', 'learning_rate': 0.0045,
        'verbose': 0, 'num_iterations': 500, 'bagging_fraction': 0.95, 'bagging_freq': 1,
        'bagging_seed': 42 + seed, 'feature_fraction': 0.95, 'feature_fraction_seed': 42 + seed,
        'max_bin': 100, 'max_depth': 3, 'num_rounds': 800, 'num_threads': N_JOBS,
    }


class _LightGBM:
    """l. 206–207 and 223–225: lgb.train with the author's params and 800 rounds."""

    def __init__(self, seed: int) -> None:
        self.seed = seed

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "_LightGBM":
        self.booster_ = lgb.train(_lgb_params(self.seed), lgb.Dataset(X, y), num_boost_round=800)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return np.asarray(self.booster_.predict(X))


def _new(model: Any) -> Any:
    return clone(model) if isinstance(model, BaseEstimator) else _LightGBM(model.seed)


def _stack_column(model: Any, train: pd.DataFrame, col: list[str], label: pd.Series) -> tuple[np.ndarray, Any]:
    """get_sklearn_stack_data / get_lgb_stack_data (l. 195–279): out-of-fold predictions on 5
    unshuffled folds and the model refitted on every training row for the test."""
    train = train.reset_index(drop=True)
    oof = []
    for train_index, test_index in KFold(n_splits=5, shuffle=False).split(train):
        fold = _new(model).fit(train.iloc[train_index][col], label.iloc[train_index])
        oof.append(fold.predict(train.iloc[test_index][col]))
    return np.concatenate(oof), _new(model).fit(train[col], label)


class AuthorBlend(RegressorMixin, BaseEstimator):
    """l. 285–382: 0.30 of the xgboost-stacked GBDT/Lasso/LightGBM plus 0.70 of one xgboost."""

    def __init__(self, random_state: int = 0, xgb_max_depth: int = 4, gb_max_depth: int = 4) -> None:
        self.random_state = random_state
        self.xgb_max_depth = xgb_max_depth
        self.gb_max_depth = gb_max_depth

    def fit(self, X: pd.DataFrame, y: Any) -> "AuthorBlend":
        s = self.random_state
        train = X.reset_index(drop=True)
        y = pd.Series(np.asarray(y, dtype=float), name='y')
        y_mean = float(np.mean(y))

        self.col1_ = [c for c in train.columns if c != 'ID']
        self.decomp1_, train1 = _fit_decompositions(train, self.col1_, 420 + s)
        self.col_ = list(train1.columns)
        shuffled = train1.assign(y=y.to_numpy()).sample(frac=1, random_state=SHUFFLE_SEED)
        label = shuffled['y']
        gb1 = GradientBoostingRegressor(n_estimators=1000, max_features=0.95, learning_rate=0.005,
                                        max_depth=self.gb_max_depth, random_state=s)
        las1 = Lasso(alpha=5, random_state=42 + s)
        self.level1_ = {}
        oof = {}
        for name, model in (('gbdt', gb1), ('las', las1), ('lgb', _LightGBM(s))):
            oof[name], self.level1_[name] = _stack_column(model, shuffled, self.col_, label)
        stack_train = pd.DataFrame({k: oof[k] for k in ('gbdt', 'lgb', 'las')})
        meta_params = {'eta': 0.005, 'max_depth': 2, 'objective': 'reg:linear', 'eval_metric': 'rmse',
                       'base_score': y_mean, 'silent': 1, 'nthread': N_JOBS}
        self.meta_ = xgb.train(meta_params, xgb.DMatrix(stack_train, label.to_numpy()), num_boost_round=900)

        self.decomp2_, train2 = _fit_decompositions(train1, self.col_, 420 + s)
        xgb_params = {'n_trees': 520, 'eta': 0.0045, 'max_depth': self.xgb_max_depth, 'subsample': 0.93,
                      'objective': 'reg:linear', 'eval_metric': 'rmse', 'base_score': y_mean,
                      'silent': 0, 'seed': 42 + s, 'nthread': N_JOBS}
        self.xgb_ = xgb.train(xgb_params, xgb.DMatrix(train2, y.to_numpy()), num_boost_round=1250)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        test = X.reset_index(drop=True)
        test1 = _add_decompositions(test, self.col1_, self.decomp1_)
        stack_test = pd.DataFrame({k: self.level1_[k].predict(test1[self.col_]) for k in ('gbdt', 'lgb', 'las')})
        pred_1 = self.meta_.predict(xgb.DMatrix(stack_test))
        test2 = _add_decompositions(test1, self.col_, self.decomp2_)
        y_pred = self.xgb_.predict(xgb.DMatrix(test2))
        average = 0.70 * y_pred + 0.30 * pred_1
        probed = np.array([LEAKS.get(int(i), np.nan) for i in test['ID'].to_numpy()])
        return np.where(np.isnan(probed), average, probed)


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    return Pipeline([("encode", AuthorEncode()), ("model", AuthorBlend())])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    train, held = frame.loc[~test], frame.loc[test]
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    y = train[TARGET].to_numpy()
    prepare, model = pipeline[:-1], pipeline.steps[-1][1]
    features = prepare.fit_transform(pd.concat([train, held]).drop(columns=[TARGET]))
    model.fit(features.iloc[:len(train)], y)
    predicted = model.predict(features.iloc[len(train):])
    return RunResult(float(r2_score(held[TARGET], predicted)), held.index.to_numpy(), predicted)
