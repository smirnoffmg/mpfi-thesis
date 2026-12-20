"""CES adapter: Kaggle kernel aharless/xgboost-cv-lb-284 (E70, 05.11.2026).

porto-seguro-safe-driver-prediction: whether a driver files a claim next year, scored by
normalized Gini. The notebook's model re-expressed as a scikit-learn Pipeline; the notebook
is not executed. Cell numbers are those of xgboost-cv-lb-284.ipynb.

  encode   — cell 6 reads -1 as missing (na_values="-1"): every -1 becomes NaN here.
             Cell 8: two combination columns, str(ps_reg_01) + "_" + str(ps_car_02_cat)
             and str(ps_reg_01) + "_" + str(ps_car_04_cat), label encoded over the training
             and test rows together (the author fits LabelEncoder on train + test); like the
             author, the encoder is fitted on every row at once, the training part and the
             holdout. The author reads the two files apart, so str() sees each part's own
             dtype: on our parts ps_car_02_cat has a missing value in training (float, "1.0")
             and none in the holdout (int, "1"), and the strings are built per part here too.
             Then the 34 columns of cell 7 (copied from olivier's kernel) and the two
             combinations, in that order.
  model    — cells 9–12: KFold(5, shuffle, random_state 1) over the training rows; in each
             fold every column with "_cat" in its name (the combinations included) gets a
             smoothed target mean of the fold's training rows (min_samples_leaf 200,
             smoothing 10, cell 5's target_encode), appended as <col>_avg, and an
             XGBClassifier (400 trees, depth 4, lr 0.07, subsample 0.8, min_child_weight 6,
             colsample_bytree 0.8, scale_pos_weight 1.6, gamma 10, reg_alpha 8,
             reg_lambda 1.3; cell 11, OPTIMIZE_ROUNDS False in cell 1) is fitted on them;
             the test score is the sum of the five folds' probabilities divided by 5, in the
             author's order and dtype.

The author's target_encode multiplies by 1 + noise_level * randn with noise_level 0: the
identity, so the draws from numpy's global generator (seeded 0 in cell 10) are not made
here. The out-of-fold validation predictions only feed printed Gini scores and
xgb_valid.csv (cells 12–13); they are not computed. Not carried over: prints, the
validation file (cell 13) and the submission file (cell 14).

Seeds: the fold seed 1 is the author's and stays fixed; the author leaves XGBoost's seed at
the library default (0), which takes the run's seed here.

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
normalized Gini as cell 4 computes it, predictions are labels at the training part's class
share (20.10/5).
"""

import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBClassifier

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "aharless/xgboost-cv-lb-284"
COMPETITION = "porto-seguro-safe-driver-prediction"
TASK = "binary"
TARGET = "target"
METRIC = "normalized_gini"
MSS_COLUMNS = ("ps_car_11_cat", "ps_calc_02", "ps_car_12")  # 20.10/4; only ps_car_12 reaches the model
MODEL_PARAMS = ("max_depth", "min_child_weight")
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))

TRAIN_FEATURES = [
    "ps_car_13", "ps_reg_03", "ps_ind_05_cat", "ps_ind_03", "ps_ind_15", "ps_reg_02",
    "ps_car_14", "ps_car_12", "ps_car_01_cat", "ps_car_07_cat", "ps_ind_17_bin",
    "ps_car_03_cat", "ps_reg_01", "ps_car_15", "ps_ind_01", "ps_ind_16_bin", "ps_ind_07_bin",
    "ps_car_06_cat", "ps_car_04_cat", "ps_ind_06_bin", "ps_car_09_cat", "ps_car_02_cat",
    "ps_ind_02_cat", "ps_car_11", "ps_car_05_cat", "ps_calc_09", "ps_calc_05",
    "ps_ind_08_bin", "ps_car_08_cat", "ps_ind_09_bin", "ps_ind_04_cat", "ps_ind_18_bin",
    "ps_ind_12_bin", "ps_ind_14",
]
COMBS = [("ps_reg_01", "ps_car_02_cat"), ("ps_reg_01", "ps_car_04_cat")]


def eval_gini(y_true: Any, y_prob: Any) -> float:
    y_true = np.asarray(y_true)
    y_true = y_true[np.argsort(y_prob)]
    ntrue = 0
    gini = 0
    delta = 0
    n = len(y_true)
    for i in range(n - 1, -1, -1):
        y_i = y_true[i]
        ntrue += y_i
        gini += y_i * delta
        delta += 1 - y_i
    return float(1 - 2 * gini / (ntrue * (n - ntrue)))


def _combo(df: pd.DataFrame, f1: str, f2: str) -> pd.Series:
    return df[f1].apply(lambda x: str(x)) + "_" + df[f2].apply(lambda x: str(x))


def _read(X: pd.DataFrame) -> pd.DataFrame:
    return X.replace(-1, np.nan)


class CombinationCodes(BaseEstimator, TransformerMixin):
    """Cells 6–8: -1 as missing, the two combinations label encoded over the rows fitted on.

    The author reads train and test apart, so a column is float in a part that has a -1 and
    int in one that has none, and str() writes "1.0" or "1": the strings are built per part
    (the first `first_part` rows, then the rest), and transform takes one part at a time.
    """

    def __init__(self, first_part: int = 0) -> None:
        self.first_part = first_part

    def fit(self, X: pd.DataFrame, y: Any = None) -> "CombinationCodes":
        cut = self.first_part or len(X)
        parts = [_read(X.iloc[:cut]), _read(X.iloc[cut:])]
        self.encoders_ = {
            f1 + "_plus_" + f2: LabelEncoder().fit(
                [v for part in parts for v in _combo(part, f1, f2).values]
            )
            for f1, f2 in COMBS
        }
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = _read(X)
        for f1, f2 in COMBS:
            name = f1 + "_plus_" + f2
            X[name] = self.encoders_[name].transform(list(_combo(X, f1, f2).values))
        return X[TRAIN_FEATURES + list(self.encoders_)]


def _averages(trn_series: pd.Series, target: pd.Series, min_samples_leaf: int,
              smoothing: float) -> tuple[pd.DataFrame, float]:
    """The first half of cell 5's target_encode: smoothed means by category."""
    temp = pd.concat([trn_series, target], axis=1)
    averages = temp.groupby(by=trn_series.name)[target.name].agg(["mean", "count"])
    smoothing = 1 / (1 + np.exp(-(averages["count"] - min_samples_leaf) / smoothing))
    prior = target.mean()
    averages[target.name] = prior * (1 - smoothing) + averages["mean"] * smoothing
    averages.drop(["mean", "count"], axis=1, inplace=True)
    return averages, prior


def _encode(series: pd.Series, name: str, averages: pd.DataFrame, target_name: str,
            prior: float) -> pd.Series:
    """The second half of target_encode, as applied to each of its three series."""
    out = pd.merge(
        series.to_frame(series.name),
        averages.reset_index().rename(columns={'index': target_name, target_name: 'average'}),
        on=series.name,
        how='left')['average'].rename(name + '_mean').fillna(prior)
    out.index = series.index
    return out


class FoldTargetXGB(ClassifierMixin, BaseEstimator):
    """Cells 9–12: five folds, target means per fold, an XGBoost per fold, test scores averaged."""

    def __init__(self, n_estimators: int = 400, max_depth: int = 4, learning_rate: float = 0.07,
                 subsample: float = .8, min_child_weight: float = 6, colsample_bytree: float = .8,
                 scale_pos_weight: float = 1.6, gamma: float = 10, reg_alpha: float = 8,
                 reg_lambda: float = 1.3, n_splits: int = 5, fold_seed: int = 1,
                 min_samples_leaf: int = 200, smoothing: float = 10,
                 random_state: int = 0) -> None:
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.subsample = subsample
        self.min_child_weight = min_child_weight
        self.colsample_bytree = colsample_bytree
        self.scale_pos_weight = scale_pos_weight
        self.gamma = gamma
        self.reg_alpha = reg_alpha
        self.reg_lambda = reg_lambda
        self.n_splits = n_splits
        self.fold_seed = fold_seed
        self.min_samples_leaf = min_samples_leaf
        self.smoothing = smoothing
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y: Any) -> "FoldTargetXGB":
        y = pd.Series(np.asarray(y), index=X.index, name=TARGET)
        self.classes_ = np.unique(y)
        self.f_cats_ = [f for f in X.columns if "_cat" in f]
        kf = KFold(n_splits=self.n_splits, random_state=self.fold_seed, shuffle=True)
        self.folds_ = []
        for train_index, _ in kf.split(X):
            y_train = y.iloc[train_index].copy()
            X_train = X.iloc[train_index, :].copy()
            encodings = []
            for f in self.f_cats_:
                averages, prior = _averages(X_train[f], y_train, self.min_samples_leaf, self.smoothing)
                X_train[f + "_avg"] = _encode(X_train[f], f, averages, y_train.name, prior)
                encodings.append((f, averages, prior))
            model = XGBClassifier(
                n_estimators=self.n_estimators, max_depth=self.max_depth,
                objective="binary:logistic", learning_rate=self.learning_rate,
                subsample=self.subsample, min_child_weight=self.min_child_weight,
                colsample_bytree=self.colsample_bytree, scale_pos_weight=self.scale_pos_weight,
                gamma=self.gamma, reg_alpha=self.reg_alpha, reg_lambda=self.reg_lambda,
                n_jobs=N_JOBS, random_state=self.random_state,
            )
            model.fit(X_train, y_train)
            self.folds_.append((model, encodings))
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        y_test_pred: Any = 0
        for model, encodings in self.folds_:
            X_test = X.copy()
            for f, averages, prior in encodings:
                X_test[f + "_avg"] = _encode(X_test[f], f, averages, TARGET, prior)
            y_test_pred += model.predict_proba(X_test)[:, 1]
        y_test_pred /= self.n_splits
        return np.column_stack([1 - y_test_pred, y_test_pred])

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.classes_[(self.predict_proba(X)[:, 1] >= 0.5).astype(int)]


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    return Pipeline([("encode", CombinationCodes()), ("model", FoldTargetXGB())])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    features = frame.drop(columns=[TARGET])
    train_X, held_X = features.loc[~test], features.loc[test]
    pipeline.set_params(encode__first_part=len(train_X))
    prepare, model = pipeline[:-1], pipeline.steps[-1][1]
    prepare.fit(pd.concat([train_X, held_X]))
    model.fit(prepare.transform(train_X), frame.loc[~test, TARGET])
    scores = model.predict_proba(prepare.transform(held_X))[:, 1]
    metric = eval_gini(frame.loc[test, TARGET].to_numpy(), scores)
    labels = kaggle.labels_at_share(scores, float(frame.loc[~test, TARGET].mean()))
    return RunResult(metric, frame.index[test].to_numpy(), labels)
