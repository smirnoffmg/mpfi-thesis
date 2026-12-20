"""CES adapter: Kaggle kernel prashantkikani/ensembling-has-always-been-the-answer (E70, 06.11.2026).

santander-value-prediction-challenge: the value of a customer's transactions, scored by
RMSLE. The script's last submission (lgb_cb.csv, line 310; 21.10/1) re-expressed as a
scikit-learn Pipeline; the script is not executed. Line numbers are those of
original/ensembling-has-always-been-the-answer.py.

  lightgbm — lines 49–186: log1p of the target, one lgb.Dataset of every column but ID
             (reused by every call below, as the author's lgtrain is), lgb.cv with 5
             unstratified folds (seed 23), early stopping after 75 rounds, at learning
             rates 0.01, 0.012, 0.008, 0.016 (lines 91–143; gbdt, 200 leaves,
             feature_fraction 0.5, bagging_fraction 0.5 every 4 rounds, reg_alpha 0.3,
             reg_lambda 0.1, min_child_weight 10, zero_as_missing). The round count of
             the best CV score is taken (lines 145–146); the parameters are the one dict
             every row of the author's `results` refers to, so they carry the last
             learning rate, 0.016, whichever row wins — kept. Five lgb.train with seeds
             27, 22, 300, 401, 7 (lines 153–172); their log predictions with exact zeros
             replaced by 1e-6 are averaged and expm1-ed (lines 176–179).
  catboost — lines 197–303: a RandomForestRegressor (random_state 7) on standardized
             columns of 90 % of the training rows (train_test_split random_state 5) ranks
             the columns; the 600 most important are kept (line 212), then those with at
             least 98 % zeros dropped (lines 219–236; a kept column with no zero at all
             raises IndexError there, as in the author's list comprehension). PCA,
             TruncatedSVD, FastICA, Gaussian and sparse random projections, 20 components
             each, random_state 17, fitted on the training rows and appended (lines
             239–281). CatBoostRegressor (1000 iterations, lr 0.1, depth 4, l2 20,
             Bernoulli subsample 0.6, overfitting detector Iter 45, random_seed 17) on
             log1p of the target in 5 shuffled folds (KFold random_state 546789), each
             stopping on its fold with use_best_model; test predictions averaged
             (lines 288–298). cb_ans = exp of that average (line 303: exp, not expm1 —
             the author's slip adds 1 to every CatBoost value; kept).
  blend    — 0.5 · lightgbm + 0.5 · catboost (line 308), the submitted lgb_cb.csv.

Seeds (offset mapping, e70.note): run seed s adds s to every estimator seed the author
typed (LightGBM 27/22/300/401/7, forest 7, decompositions 17, CatBoost 17) and to
LightGBM's default sub-seeds in lgb.cv (data 1, feature_fraction 2, bagging 3, drop 4,
objective 5, extra 6), which the author left unset there; seed 0 is the author's run.
Fixed as the author typed them: the fold seed of lgb.cv (23), the forest's holdout split
(5) and the CatBoost folds (546789).

Not transferred: printed scores (the forest's RMSLE on its 10 % split, line 210; the
CatBoost out-of-fold RMSLE, lines 299–301; the correlation of the two halves, line 307),
the feature importance table of lines 166–169 (feeds nothing), random.seed(2018) (no
draw uses Python's random), and the two intermediate submissions lgb.csv and
CB_PCA_and_stuff.csv (the blend is computed from the same arrays).

Behaviour on today's libraries (20.10/7), the same in the E71 run of the original:
LightGBM 4 takes early stopping and logging as callbacks and names the CV history
'valid rmse-mean'; pandas 3 has no DataFrame.append (rows are concatenated) and no .ix.

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), RMSLE of
the blend on it.
"""

import os
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.decomposition import PCA, FastICA, TruncatedSVD
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_log_error
from sklearn.model_selection import KFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.random_projection import GaussianRandomProjection, SparseRandomProjection

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "prashantkikani/ensembling-has-always-been-the-answer"
COMPETITION = "santander-value-prediction-challenge"
TASK = "regression"
TARGET = "target"
ID = "ID"
METRIC = "rmsle"
MSS_COLUMNS = ("f190486d6", "024c577b9", "5c6487af1")  # 20.10/4
# The boosters are built inside fit, out of reach of mpfi's own search (PPS).
MODEL_PARAMS = ("num_leaves", "depth")
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))

LGBM_PARAMS = {
    'task': 'train', 'boosting_type': 'gbdt', 'objective': 'regression', 'metric': 'rmse',
    "learning_rate": 0.01, "feature_fraction": 0.50, "bagging_fraction": 0.50,
    'bagging_freq': 4, "max_depth": -1, "reg_alpha": 0.3, "reg_lambda": 0.1,
    "min_child_weight": 10, 'zero_as_missing': True,
}
LEARNING_RATES = (0.012, 0.008, 0.016)
LGB_SEEDS = (27, 22, 300, 401, 7)
# LightGBM's default sub-seeds; lgb.cv runs on them because the author sets no seed there.
LGB_DEFAULT_SUBSEEDS = {"data_random_seed": 1, "feature_fraction_seed": 2, "bagging_seed": 3,
                        "drop_seed": 4, "objective_seed": 5, "extra_seed": 6}
N_TOP = 600
PERC_TRESHOLD = 0.98
N_COMP = 20


def _cv(params: dict[str, Any], train_set: lgb.Dataset, rounds: int, period: int,
        subseeds: dict[str, int]) -> dict[str, list[float]]:
    history = lgb.cv(
        params={**params, **subseeds}, train_set=train_set, num_boost_round=rounds,
        stratified=False, nfold=5, seed=23,
        callbacks=[lgb.early_stopping(75), lgb.log_evaluation(period)],
    )
    return {k.removeprefix("valid "): v for k, v in history.items()}


def _zero_count(column: pd.Series) -> int:
    return [i[1] for i in list(column.value_counts().items()) if i[0] == 0][0]


class AuthorBlend(RegressorMixin, BaseEstimator):
    """Lines 49–308: the LightGBM seed average and the CatBoost fold average, blended 1:1."""

    def __init__(self, random_state: int = 0, num_leaves: int = 200, depth: int = 4) -> None:
        self.random_state = random_state
        self.num_leaves = num_leaves
        self.depth = depth

    # lines 49–186
    def _fit_lightgbm(self, X: pd.DataFrame, y: np.ndarray) -> None:
        s = self.random_state
        subseeds = {k: v + s for k, v in LGB_DEFAULT_SUBSEEDS.items()}
        lgtrain = lgb.Dataset(X, np.log1p(y), feature_name="auto")
        lgbm_params = {**LGBM_PARAMS, "num_leaves": self.num_leaves, "num_threads": N_JOBS}
        results = []
        cv = _cv(lgbm_params, lgtrain, 2500, 50, subseeds)
        results.append((int(np.argmin(cv['rmse-mean'])), min(cv['rmse-mean'])))
        for rate in LEARNING_RATES:
            lgbm_params["learning_rate"] = rate
            cv = _cv(lgbm_params, lgtrain, 10000, 200, subseeds)
            results.append((int(np.argmin(cv['rmse-mean'])), min(cv['rmse-mean'])))
        scores = [score for _, score in results]
        optimal_rounds = results[int(np.argmin(scores))][0]
        # Every row of the author's results holds this same dict: the last rate wins.
        final_model_params = lgbm_params
        self.lgb_models_ = []
        for seeds_x in LGB_SEEDS:
            final_model_params["seed"] = seeds_x + s
            self.lgb_models_.append(
                lgb.train(final_model_params, lgtrain, num_boost_round=optimal_rounds + 1))
        self.lgb_rounds_ = optimal_rounds

    def _predict_lightgbm(self, X: pd.DataFrame) -> np.ndarray:
        multi_seed_pred = {seed: list(m.predict(X)) for seed, m in zip(LGB_SEEDS, self.lgb_models_)}
        sub_preds = pd.DataFrame.from_dict(multi_seed_pred).replace(0, 0.000001)
        return np.expm1(sub_preds.mean(axis=1)).to_numpy()

    # lines 197–281
    def _decompose_fit(self, train: pd.DataFrame) -> pd.DataFrame:
        seed = 17 + self.random_state
        self.decomp_ = [
            ("pca", PCA(n_components=N_COMP, random_state=seed)),
            ("ica", FastICA(n_components=N_COMP, random_state=seed)),
            ("tsvd", TruncatedSVD(n_components=N_COMP, random_state=seed)),
            ("grp", GaussianRandomProjection(n_components=N_COMP, eps=0.1, random_state=seed)),
            ("srp", SparseRandomProjection(n_components=N_COMP, dense_output=True,
                                           random_state=seed)),
        ]
        # The author fits in the order PCA, tSVD, ICA, GRP, SRP and appends in the order
        # pca, ica, tsvd, grp, srp; each object has its own seed, so fitting order is moot.
        results = {name: est.fit_transform(train) for name, est in self.decomp_}
        return self._append(train, results)

    def _append(self, frame: pd.DataFrame, results: dict[str, np.ndarray]) -> pd.DataFrame:
        frame = frame.copy()
        for i in range(1, N_COMP + 1):
            for name in ("pca", "ica", "tsvd", "grp", "srp"):
                frame[name + '_' + str(i)] = results[name][:, i - 1]
        return frame

    def _fit_catboost(self, X: pd.DataFrame, y: np.ndarray) -> None:
        col = list(X.columns)
        x1, x2, y1, y2 = train_test_split(X[col], y, test_size=0.10, random_state=5)
        scl = StandardScaler()
        model = RandomForestRegressor(n_jobs=N_JOBS, random_state=7 + self.random_state)
        model.fit(scl.fit_transform(x1), y1)
        top = pd.DataFrame({'importance': model.feature_importances_, 'feature': col}).sort_values(
            by=['importance'], ascending=[False])[:N_TOP]['feature'].values
        train = X[list(top)]
        cols_to_drop = [c for c in train.columns
                        if _zero_count(train[c]) >= train.shape[0] * PERC_TRESHOLD]
        self.cb_features_ = [c for c in train.columns if c not in cols_to_drop]
        train = self._decompose_fit(train[self.cb_features_])
        target = np.log1p(y)
        folds = KFold(n_splits=5, shuffle=True, random_state=546789)
        self.cb_models_ = []
        for trn_idx, val_idx in folds.split(train):
            cb_model = CatBoostRegressor(
                iterations=1000, learning_rate=0.1, depth=self.depth, l2_leaf_reg=20,
                bootstrap_type='Bernoulli', subsample=0.6, eval_metric='RMSE', metric_period=50,
                od_type='Iter', od_wait=45, random_seed=17 + self.random_state,
                allow_writing_files=False, thread_count=N_JOBS)
            cb_model.fit(train.iloc[trn_idx], target[trn_idx],
                         eval_set=(train.iloc[val_idx], target[val_idx]), cat_features=[],
                         use_best_model=True, verbose=False)
            self.cb_models_.append(cb_model)

    def _predict_catboost(self, X: pd.DataFrame) -> np.ndarray:
        test = X[self.cb_features_]
        test = self._append(test, {name: est.transform(test) for name, est in self.decomp_})
        sub_preds = np.zeros(test.shape[0])
        for cb_model in self.cb_models_:
            sub_preds += cb_model.predict(test) / len(self.cb_models_)
        return np.exp(sub_preds)

    def fit(self, X: pd.DataFrame, y: Any) -> "AuthorBlend":
        y = np.asarray(y, dtype=float)
        self._fit_lightgbm(X, y)
        self._fit_catboost(X, y)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self._predict_lightgbm(X) * 0.5 + self._predict_catboost(X) * 0.5


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    return Pipeline([("model", AuthorBlend())])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    features = frame.drop(columns=[TARGET, ID])
    pipeline.fit(features.loc[~test], frame.loc[~test, TARGET])
    predicted = pipeline.predict(features.loc[test])
    metric = np.sqrt(mean_squared_log_error(frame.loc[test, TARGET], predicted))
    return RunResult(float(metric), frame.index[test].to_numpy(), predicted)
