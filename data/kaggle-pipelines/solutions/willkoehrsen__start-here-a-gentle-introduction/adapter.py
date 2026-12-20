"""CES adapter: Kaggle kernel willkoehrsen/start-here-a-gentle-introduction (E70 rules, 06.11.2026).

home-credit-default-risk: whether a client will have payment difficulties. The
notebook's last submission (cell 121, baseline_lgb_domain_features.csv; 21.10/1)
re-expressed as a scikit-learn Pipeline; the notebook is not executed. Cell numbers are
those of the .ipynb.

  features — the author's preprocessing of application_train/test, kept as written and,
             like the author, run on both parts at once (the training part first, the
             holdout after, `first_part` rows):
             cell 25: LabelEncoder fitted on the training part for every text column with
             at most two distinct values (NaN counted), applied to both parts;
             cell 26: pd.get_dummies on each part apart; cell 28: align, inner join of the
             two parts' columns (a category absent from one part leaves both);
             cells 39, 41: DAYS_EMPLOYED_ANOM = (DAYS_EMPLOYED == 365243), then 365243 → NaN;
             cell 46: DAYS_BIRTH = abs(DAYS_BIRTH) on the TRAINING part only (the holdout
             keeps negative days, as the author's test did);
             cells 76–77: CREDIT_INCOME_PERCENT, ANNUITY_INCOME_PERCENT, CREDIT_TERM,
             DAYS_EMPLOYED_PERCENT (the last one has the opposite sign on the holdout).
  model    — cell 113 `model(..., encoding='ohe', n_folds=5)` called in cell 118:
             KFold(5, shuffle, random_state 50) over the training part; in each fold an
             LGBMClassifier (10000 trees, binary, class_weight balanced, lr 0.05,
             reg_alpha 0.1, reg_lambda 0.1, subsample 0.8, random_state = run seed;
             the author's 50) stops early after 100 rounds on AUC of the fold's valid and
             train sets; the holdout score is the mean of the five folds' probabilities at
             their best iteration, summed in fold order as the author does. The 'ohe'
             get_dummies and align inside model() are no-ops here (no text columns are
             left after cell 26) and are not repeated; the matrix is np.array of the frame
             without SK_ID_CURR, as the author's.

Behaviour on today's libraries (20.10/7), the same as the E71 check gives the original:
text columns are object columns, as pandas read them in 2018 (pandas 3 reads them as str,
and cell 25's `dtype == 'object'` would then encode nothing); cells 39 and 41 assign the
replaced column (under pandas 3 Copy-on-Write `replace(..., inplace=True)` on a selected
column does nothing); early stopping is a LightGBM 4 callback.

Not carried over: EDA and plots (cells 4–63, 79, 106–109, 115, 119), the polynomial
features (cells 67–74, used only by the random forest of cell 99), the earlier
submissions (logistic regression, three random forests, the LightGBM without domain
features of cell 114) and the out-of-fold scores, which do not reach the last submission.

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
ROC AUC, predictions are labels at the training part's class share (20.10/5).

num_leaves and min_child_samples are passed at LightGBM's defaults (31, 20), which the
author leaves unset, so that PPS can move them by name.

Data: the competition's training frame as check-data built it (E65), application_train
only (100000 rows), cached as <data_dir>/frame.parquet on first load
(sha256 aaa626c18ea227de1fd493635e30f5f2269dffde6acc83060c3216185a35fe2e).
"""

import os
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "willkoehrsen/start-here-a-gentle-introduction"
COMPETITION = "home-credit-default-risk"
TASK = "binary"
TARGET = "TARGET"
METRIC = "roc_auc"
MSS_COLUMNS = ("DAYS_BIRTH", "DAYS_ID_PUBLISH", "DAYS_EMPLOYED")  # 20.10/4
# The LightGBM settings live inside the wrapper; mpfi moves them by name (PPS).
MODEL_PARAMS = ("num_leaves", "min_child_samples")
SPLIT_SEED = kaggle.SPLIT_SEED
KEY = "SK_ID_CURR"

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))


def _author_features(app_train: pd.DataFrame, app_test: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    le = LabelEncoder()
    for col in app_train:
        if app_train[col].dtype == 'object':
            if len(list(app_train[col].unique())) <= 2:
                le.fit(app_train[col])
                app_train[col] = le.transform(app_train[col])
                app_test[col] = le.transform(app_test[col])
    app_train = pd.get_dummies(app_train)
    app_test = pd.get_dummies(app_test)
    app_train, app_test = app_train.align(app_test, join='inner', axis=1)
    app_train['DAYS_EMPLOYED_ANOM'] = app_train["DAYS_EMPLOYED"] == 365243
    app_train['DAYS_EMPLOYED'] = app_train['DAYS_EMPLOYED'].replace({365243: np.nan})
    app_test['DAYS_EMPLOYED_ANOM'] = app_test["DAYS_EMPLOYED"] == 365243
    app_test["DAYS_EMPLOYED"] = app_test["DAYS_EMPLOYED"].replace({365243: np.nan})
    app_train['DAYS_BIRTH'] = abs(app_train['DAYS_BIRTH'])
    for d in (app_train, app_test):
        d['CREDIT_INCOME_PERCENT'] = d['AMT_CREDIT'] / d['AMT_INCOME_TOTAL']
        d['ANNUITY_INCOME_PERCENT'] = d['AMT_ANNUITY'] / d['AMT_INCOME_TOTAL']
        d['CREDIT_TERM'] = d['AMT_ANNUITY'] / d['AMT_CREDIT']
        d['DAYS_EMPLOYED_PERCENT'] = d['DAYS_EMPLOYED'] / d['DAYS_BIRTH']
    return app_train, app_test


class AuthorFeatures(BaseEstimator, TransformerMixin):
    """Cells 25–77 over every row; the first `first_part` rows are the author's train."""

    def __init__(self, first_part: int = 0) -> None:
        self.first_part = first_part

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorFeatures":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.astype({c: object for c in X.columns if pd.api.types.is_string_dtype(X[c])})
        cut = self.first_part or len(X)
        train = X.iloc[:cut].reset_index(drop=True)
        test = X.iloc[cut:].reset_index(drop=True)
        train, test = _author_features(train, test)
        return pd.concat([train, test], ignore_index=True)


class FoldAveragedLightGBM(ClassifierMixin, BaseEstimator):
    """Cell 113: five LightGBM folds, each stopping early; the test score is their mean."""

    def __init__(self, n_folds: int = 5, fold_seed: int = 50, random_state: int = 0,
                 num_leaves: int = 31, min_child_samples: int = 20) -> None:
        self.n_folds = n_folds
        self.fold_seed = fold_seed
        self.random_state = random_state
        self.num_leaves = num_leaves
        self.min_child_samples = min_child_samples

    def fit(self, X: pd.DataFrame, y: Any) -> "FoldAveragedLightGBM":
        labels = np.asarray(y)
        self.classes_ = np.unique(labels)
        features = np.array(X.drop(columns=[KEY]))
        k_fold = KFold(n_splits=self.n_folds, shuffle=True, random_state=self.fold_seed)
        self.models_ = []
        for train_indices, valid_indices in k_fold.split(features):
            train_features, train_labels = features[train_indices], labels[train_indices]
            valid_features, valid_labels = features[valid_indices], labels[valid_indices]
            model = lgb.LGBMClassifier(n_estimators=10000, objective='binary',
                                       class_weight='balanced', learning_rate=0.05,
                                       reg_alpha=0.1, reg_lambda=0.1, subsample=0.8,
                                       n_jobs=N_JOBS, random_state=self.random_state,
                                       num_leaves=self.num_leaves,
                                       min_child_samples=self.min_child_samples, verbose=-1)
            model.fit(train_features, train_labels, eval_metric='auc',
                      eval_set=[(valid_features, valid_labels), (train_features, train_labels)],
                      eval_names=['valid', 'train'], categorical_feature='auto',
                      callbacks=[lgb.early_stopping(100, verbose=False)])
            self.models_.append(model)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        test_features = np.array(X.drop(columns=[KEY]))
        positive = np.zeros(test_features.shape[0])
        for model in self.models_:
            positive += model.predict_proba(
                test_features, num_iteration=model.best_iteration_)[:, 1] / self.n_folds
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
    return Pipeline([("features", AuthorFeatures()), ("model", FoldAveragedLightGBM())])


def scores(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> tuple[np.ndarray, np.ndarray]:
    """The holdout mask and the holdout's probabilities of the positive class."""
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    train, held = frame.loc[~test], frame.loc[test]
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    if "features" in pipeline.named_steps:
        pipeline.set_params(features__first_part=len(train))
    prepare, model = pipeline[:-1], pipeline.steps[-1][1]
    features = prepare.fit_transform(pd.concat([train, held]).drop(columns=[TARGET]))
    model.fit(features.iloc[:len(train)], train[TARGET].to_numpy())
    return test, model.predict_proba(features.iloc[len(train):])[:, 1]


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test, probabilities = scores(pipeline, frame, model_seed, split_seed)
    metric = roc_auc_score(frame.loc[test, TARGET], probabilities)
    labels = kaggle.labels_at_share(probabilities, float(frame.loc[~test, TARGET].mean()))
    return RunResult(float(metric), frame.index[test].to_numpy(), labels)
