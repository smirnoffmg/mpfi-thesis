"""CES adapter: Kaggle kernel bannourchaker/credit-top5-solution-evaluation-all (E70, 01.11.2026).

GiveMeSomeCredit: whether a borrower will be seriously delinquent within two years. The
notebook's only submission, sclf1.csv (cells 70–71), is the mean over the ten folds of
cell 54 of the test probabilities of pipe1_model_lgbm_woe_powertransformer2 (cell 35);
that model is re-expressed here as a scikit-learn Pipeline, the notebook is not
executed. Cell numbers are those of credit-top5-solution-evaluation-all.ipynb.

  prep  — AuthorPrep, over the training part and the holdout as over the author's train
          and test files:
          · "Unnamed: 0" and the target dropped (cell 13);
          · reduce_mem_usage of each table apart (cell 7): integers to the smallest int
            type, floats to float16 within its range, else float32;
          · MonthlyIncome gaps predicted by SimpleImputer(median, indicator) →
            PowerTransformer → XGBRegressor(param of cell 12, random_state 42), fitted
            on the rows of both tables together that have an income (cells 12–13);
          · NumberOfDependents gaps predicted by PowerTransformer → the same
            XGBRegressor, fitted on both tables together as they were before the income
            was filled, predicting from rows whose income is already filled (cell 14);
          · columns in the order of cell 15 (num_features1 + num_features2).
          Like the author's train/test concatenation it is fitted on every row at once:
          the training part first, the holdout after (`first_part` rows); no target
          reaches the regressors.
  model — FoldAverage (cell 54): StratifiedKFold(10, shuffle, random_state 42) over the
          training part; in each fold a fresh copy of
            preprocessor — ColumnTransformer over the numeric dtypes of cell 21:
                           SimpleImputer(median, indicator) → PowerTransformer →
                           KMeansWOE (cell 23: MiniBatchKMeans(11, random_state 0) and
                           the weight of evidence of its cluster appended as a column)
                           → PolynomialFeatures(2) (cell 25);
            reducedim    — SelectPercentile(f_classif, 95) (cell 35);
            classifier   — LGBMClassifier(lgbm_param2: lr 0.0018, max_depth 8,
                           min_samples_leaf 47, subsample 0.857 without bagging_freq,
                           5000 trees, random_state 42; cell 35)
          is fitted on the fold's training rows; the holdout probability is the mean of
          the ten (cells 54, 70).

The weight of evidence of cell 23 is fitted on a frame of cluster labels with a fresh
index 0..m-1 and on the fold's target, which keeps the fold's row labels. The author's
category_encoders (2.3 and before) did not compare the two indexes, and its groupby
paired each target label with the cluster at that position number: the WOE comes from
clusters and targets of different rows, only target labels below m take part, while the
global sums take the whole fold. Today's category_encoders refuses mismatched indexes;
KMeansWOE does what the author's library did, and the E71 run of the original restores
that library's input handling (original-env/patches-modern.md). Kept as the author ran it.

Behaviour on today's libraries (20.10/7), the same as the E71 check gives the original:
the author's pandas (1.3) wrote float32 predictions into the float16 NumberOfDependents
column as float16 (can_hold_element has no itemsize check for floats); pandas 3 raises,
so a prediction is cast to the column's dtype.

Seeds: the run's model seed s is added to each of the author's seeds (imputing boosters
42, k-means 0, folds 42, LightGBM 42); at s = 0 they are the author's.

Not carried over: the bins of cell 15 (KBinsDiscretizer columns of dtype category, which
the numeric selection of cells 21 and 25 leaves out, so no model sees them); the other
models and pipes (cells 28–45), none of which feeds the submission; the resampling of
cells 48–52 (its output is not used); plots and printed fold scores (cells 53–54); the
SHAP explanation (cells 56–68).

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
ROC AUC, predictions are labels at the training part's class share (20.10/5).
"""

import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin, clone
from sklearn.cluster import MiniBatchKMeans
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.feature_selection import SelectPercentile, f_classif
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, PowerTransformer
from xgboost import XGBRegressor

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "bannourchaker/credit-top5-solution-evaluation-all"
COMPETITION = "GiveMeSomeCredit"
TASK = "binary"
TARGET = "SeriousDlqin2yrs"
METRIC = "roc_auc"
MSS_COLUMNS = (  # 20.10/4
    "RevolvingUtilizationOfUnsecuredLines",
    "NumberOfTimes90DaysLate",
    "NumberOfTime30-59DaysPastDueNotWorse",
)
# The LightGBM sits inside the fold average; mpfi moves its settings by these paths (PPS).
MODEL_PARAMS = ("estimator__classifier__max_depth", "estimator__classifier__learning_rate")
SPLIT_SEED = kaggle.SPLIT_SEED
ID = "Unnamed: 0"

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))
NUMERIC_DTYPES = ['int64', 'int16', 'float16', 'float32', 'float64', 'int8']
NUM_FEATURES1 = ["RevolvingUtilizationOfUnsecuredLines", "DebtRatio", "MonthlyIncome"]
NUM_FEATURES2 = ["NumberOfDependents", "NumberOfTime60-89DaysPastDueNotWorse", "NumberRealEstateLoansOrLines",
                 "NumberOfTimes90DaysLate", "NumberOfOpenCreditLinesAndLoans",
                 "NumberOfTime30-59DaysPastDueNotWorse", "age"]
IMPUTE_PARAMS = {
    "verbosity": 0, 'objective': 'reg:squarederror', 'eval_metric': 'mae', 'booster': 'gbtree',
    'lambda': 8.544792472633987e-07, 'alpha': 0.31141671752487043, 'subsample': 0.8779467596981366,
    'colsample_bytree': 0.9759532762677546, 'learning_rate': 0.008686087328805853, 'n_estimators': 6988,
    'max_depth': 9, 'min_child_weight': 2, 'eta': 3.7603213457541647e-06, 'gamma': 2.1478058456847449e-07,
    'grow_policy': 'lossguide',
}
LGBM_PARAMS = {
    'learning_rate': 0.0018069834369607075, 'max_depth': 8, 'min_samples_leaf': 47,
    'subsample': 0.8573598985000007, 'n_estimators': 5000, 'verbose': -1, 'metric': 'auc',
    'boosting_type': 'gbdt',
}


def _reduce_mem_usage(df: pd.DataFrame) -> pd.DataFrame:
    """Cell 7, without its prints."""
    df = df.copy()
    for col in df.columns:
        col_type = df[col].dtype
        if col_type != object and col_type.name != 'category':
            c_min = df[col].min()
            c_max = df[col].max()
            if str(col_type)[:3] == 'int':
                if c_min > np.iinfo(np.int8).min and c_max < np.iinfo(np.int8).max:
                    df[col] = df[col].astype(np.int8)
                elif c_min > np.iinfo(np.int16).min and c_max < np.iinfo(np.int16).max:
                    df[col] = df[col].astype(np.int16)
                elif c_min > np.iinfo(np.int32).min and c_max < np.iinfo(np.int32).max:
                    df[col] = df[col].astype(np.int32)
                elif c_min > np.iinfo(np.int64).min and c_max < np.iinfo(np.int64).max:
                    df[col] = df[col].astype(np.int64)
            else:
                if c_min > np.finfo(np.float16).min and c_max < np.finfo(np.float16).max:
                    df[col] = df[col].astype(np.float16)
                elif c_min > np.finfo(np.float32).min and c_max < np.finfo(np.float32).max:
                    df[col] = df[col].astype(np.float32)
                else:
                    df[col] = df[col].astype(np.float64)
        else:
            df[col] = df[col].astype('category')
    return df


def _fill(part: pd.DataFrame, column: str, model: Pipeline) -> None:
    missing = part[column].isnull()
    if missing.any():
        predicted = model.predict(part[missing].drop([column], axis=1))
        part.loc[missing, column] = predicted.astype(part[column].dtype)


class AuthorPrep(BaseEstimator, TransformerMixin):
    """Cells 7 and 12–15 over every row; the parts are reduced and filled apart, as the author's files."""

    def __init__(self, first_part: int = 0, random_state: int = 42) -> None:
        self.first_part = first_part
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorPrep":
        return self

    def _regressor(self, imputer: bool) -> Pipeline:
        steps: list[tuple[str, Any]] = []
        if imputer:
            steps.append(('imputer', SimpleImputer(strategy='median', add_indicator=True)))
        steps.append(('scaler', PowerTransformer()))
        booster = XGBRegressor(**IMPUTE_PARAMS, random_state=self.random_state, n_jobs=N_JOBS)
        return Pipeline(steps=[('preprocessor', Pipeline(steps=steps)), ('classifier', booster)])

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.drop(columns=[ID, TARGET], errors="ignore").reset_index(drop=True)
        cut = self.first_part or len(X)
        parts = [_reduce_mem_usage(X.iloc[:cut].reset_index(drop=True))]
        if cut < len(X):
            parts.append(_reduce_mem_usage(X.iloc[cut:].reset_index(drop=True)))
        both = pd.concat(parts, axis=0)
        known = both[both['MonthlyIncome'].notnull()]
        income = self._regressor(imputer=True).fit(known.drop(["MonthlyIncome"], axis=1), known['MonthlyIncome'])
        for part in parts:
            _fill(part, 'MonthlyIncome', income)
        known = both[both['NumberOfDependents'].notnull()]
        dependents = self._regressor(imputer=False).fit(
            known.drop(["NumberOfDependents"], axis=1), known['NumberOfDependents'])
        for part in parts:
            _fill(part, 'NumberOfDependents', dependents)
        return pd.concat([part.loc[:, NUM_FEATURES1 + NUM_FEATURES2] for part in parts], axis=0,
                         ignore_index=True)


class KMeansWOE(BaseEstimator, TransformerMixin):
    """Cell 23: the k-means cluster's weight of evidence appended, paired as the author's library paired it."""

    def __init__(self, num_clusters: int = 11, random_state: int = 0) -> None:
        self.num_clusters = num_clusters
        self.random_state = random_state

    def fit(self, X: Any, y: Any = None) -> "KMeansWOE":
        self.kmeans_ = MiniBatchKMeans(n_clusters=self.num_clusters, random_state=self.random_state).fit(X)
        clusters = pd.Series(self.kmeans_.predict(X))
        target = (y if isinstance(y, pd.Series) else pd.Series(np.asarray(y))).astype(float)
        # Target labels meet cluster positions (category_encoders 2.3, see the module docstring).
        stats = target.groupby(clusters).agg(['sum', 'count'])
        total, count = target.sum(), target.count()
        nominator = (stats['sum'] + 1.0) / (total + 2 * 1.0)
        denominator = ((stats['count'] - stats['sum']) + 1.0) / (count - total + 2 * 1.0)
        woe = np.log(nominator / denominator)
        woe[stats['count'] == 1] = 0
        self.woe_ = {int(c): float(woe[c]) if c in woe.index else np.nan for c in np.unique(clusters)}
        return self

    def transform(self, X: Any) -> np.ndarray:
        clusters = self.kmeans_.predict(X)
        encoded = np.array([self.woe_.get(int(c), 0.0) for c in clusters], dtype=float)
        return np.hstack((X, encoded.reshape(-1, 1)))


class FoldAverage(ClassifierMixin, BaseEstimator):
    """Cells 54 and 70: a copy of the estimator per stratified fold, test probabilities averaged."""

    def __init__(self, estimator: Any = None, n_splits: int = 10, random_state: int = 42) -> None:
        self.estimator = estimator
        self.n_splits = n_splits
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y: Any) -> "FoldAverage":
        X = X.reset_index(drop=True)
        y = pd.Series(np.asarray(y))
        self.classes_ = np.unique(y)
        folds = StratifiedKFold(n_splits=self.n_splits, shuffle=True, random_state=self.random_state)
        self.estimators_ = []
        for train_idx, _ in folds.split(X, y):
            estimator = clone(self.estimator)
            estimator.fit(X.iloc[list(train_idx), :], y[list(train_idx)])
            self.estimators_.append(estimator)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        positive = np.mean(np.column_stack([e.predict_proba(X)[:, 1] for e in self.estimators_]), axis=1)
        return np.column_stack([1 - positive, positive])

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
    numeric = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median', add_indicator=True)),
        ('scaler', PowerTransformer()),
        ('kmeans', KMeansWOE()),
        ('polynominal_features', PolynomialFeatures(degree=2)),
    ])
    lgbm = Pipeline(steps=[
        ('preprocessor', ColumnTransformer(
            transformers=[('numerical', numeric, make_column_selector(dtype_include=NUMERIC_DTYPES))])),
        ('reducedim', SelectPercentile(f_classif, percentile=95)),
        ('classifier', LGBMClassifier(**LGBM_PARAMS, random_state=42, n_jobs=N_JOBS)),
    ])
    return Pipeline([("prep", AuthorPrep()), ("model", FoldAverage(lgbm))])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    train, held = frame.loc[~test], frame.loc[test]
    seeded = {k: v + model_seed for k, v in pipeline.get_params().items()
              if k.endswith("random_state") and isinstance(v, int)}
    pipeline = pipeline.set_params(**seeded)
    if "prep" in pipeline.named_steps:
        pipeline.set_params(prep__first_part=len(train))
    prepare, model = pipeline[:-1], pipeline.steps[-1][1]
    features = prepare.fit_transform(pd.concat([train, held]).drop(columns=[TARGET]))
    model.fit(features.iloc[:len(train)], train[TARGET].to_numpy())
    probabilities = model.predict_proba(features.iloc[len(train):])[:, 1]
    metric = roc_auc_score(held[TARGET], probabilities)
    labels = kaggle.labels_at_share(probabilities, float(train[TARGET].mean()))
    return RunResult(float(metric), held.index.to_numpy(), labels)
