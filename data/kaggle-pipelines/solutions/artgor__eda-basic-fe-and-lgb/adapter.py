"""CES adapter: Kaggle kernel artgor/eda-basic-fe-and-lgb (E70, 04.11.2026).

home-credit-default-risk: whether a client will have payment difficulties. The
notebook's submitted model re-expressed as a scikit-learn Pipeline; the notebook is not
executed. Cell numbers are those of eda-basic-fe-and-lgb.ipynb.

  features — the author's feature code on the application table, kept as written:
             OBS/DEF_30/60_CNT_SOCIAL_CIRCLE above 1 become the string '1+' (cells 45, 77),
             age = DAYS_BIRTH / -365 (cells 65, 77), DAYS_EMPLOYED 365243 → 0 and
             years_employed = DAYS_EMPLOYED / -365 (cells 68, 77), log1p of
             AMT_INCOME_TOTAL and AMT_CREDIT, OWN_CAR_AGE gaps → 0 and six "app ..."
             ratio and difference columns (cells 76, 77); the 21 listed columns (16 text
             columns, the four social-circle columns, WEEKDAY_APPR_PROCESS_START twice)
             as LabelEncoder codes of their string form over the training and test rows
             together (cell 78); every remaining gap → 0 (cell 82); SK_ID_CURR dropped
             (cell 83). Like the author's encoder over train and test, it is fitted on
             every row at once: the training part first, the holdout after.
  model    — the vote of ten LGBMClassifier (colsample_bytree 0.8, learning_rate 0.01,
             num_leaves 34, subsample 0.97, max_depth 8, reg_alpha 0.03, reg_lambda 0.07,
             min_split_gain 0.01, other settings default), one per fold of a shuffled
             StratifiedKFold(10, random_state 42) of the training rows, each stopped
             after 50 rounds without gain in AUC or log loss of its own validation fold;
             the score is the mean of the ten predicted labels, as the author averages
             clf.predict, not probabilities (cells 87, 88).

The author sets no seed on LightGBM; here the run's model seed is its random_state.
subsample without subsample_freq draws no bags, so only colsample_bytree is random.
The contact_info column of cell 42 is built on train only and dropped in cell 83, so it
is not built here.

Not carried over: EDA and plots (cells 6–73), the dart model of cell 85 and its feature
importance (cell 86) — trained on a split, never used for the submission (21.10/1:
what the code submits) — and the submission file (cell 88). The side tables that cell 3
reads are never used by the model.

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
ROC AUC of the vote, predictions are labels at the training part's class share (20.10/5);
ties of the vote go to the earlier row.

Data: the competition's training frame as check-data built it (E65), cached as
<data_dir>/frame.parquet on first load.
"""

import os
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin, clone
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "artgor/eda-basic-fe-and-lgb"
COMPETITION = "home-credit-default-risk"
TASK = "binary"
TARGET = "TARGET"
METRIC = "roc_auc"
MSS_COLUMNS = ("DAYS_BIRTH", "DAYS_ID_PUBLISH", "DAYS_EMPLOYED")  # 20.10/4
SPLIT_SEED = kaggle.SPLIT_SEED
KEY = "SK_ID_CURR"

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))

SOCIAL = ["OBS_30_CNT_SOCIAL_CIRCLE", "DEF_30_CNT_SOCIAL_CIRCLE",
          "OBS_60_CNT_SOCIAL_CIRCLE", "DEF_60_CNT_SOCIAL_CIRCLE"]
ENCODED = ['FONDKAPREMONT_MODE', 'HOUSETYPE_MODE', 'WALLSMATERIAL_MODE', 'EMERGENCYSTATE_MODE',
           'OBS_30_CNT_SOCIAL_CIRCLE', 'DEF_30_CNT_SOCIAL_CIRCLE', 'OBS_60_CNT_SOCIAL_CIRCLE',
           'DEF_60_CNT_SOCIAL_CIRCLE', 'NAME_CONTRACT_TYPE', 'CODE_GENDER', 'FLAG_OWN_CAR',
           'FLAG_OWN_REALTY', 'NAME_TYPE_SUITE', 'NAME_INCOME_TYPE', 'NAME_EDUCATION_TYPE',
           'NAME_FAMILY_STATUS', 'NAME_HOUSING_TYPE', 'OCCUPATION_TYPE',
           'WEEKDAY_APPR_PROCESS_START', 'ORGANIZATION_TYPE', 'WEEKDAY_APPR_PROCESS_START']
LGB_PARAMS = {'colsample_bytree': 0.8, 'learning_rate': 0.01, 'num_leaves': 34,
              'subsample': 0.97, 'max_depth': 8, 'reg_alpha': 0.03, 'reg_lambda': 0.07,
              'min_split_gain': 0.01}


def _as_str(column: pd.Series) -> pd.Series:
    # Old pandas' astype(str) wrote gaps as 'nan'; pandas 3 keeps them missing.
    return column.astype(object).map(str)


class AuthorFeatures(BaseEstimator, TransformerMixin):
    """Cells 45, 65, 68, 76–78, 82, 83 over every row given."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorFeatures":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()
        for col in SOCIAL:
            above = df[col] > 1
            df[col] = df[col].astype(object)
            df.loc[above, col] = '1+'
        df['age'] = df['DAYS_BIRTH'] / -365
        df.loc[df['DAYS_EMPLOYED'] == 365243, 'DAYS_EMPLOYED'] = 0
        df['years_employed'] = df['DAYS_EMPLOYED'] / -365
        df['AMT_INCOME_TOTAL'] = np.log1p(df['AMT_INCOME_TOTAL'])
        df['AMT_CREDIT'] = np.log1p(df['AMT_CREDIT'])
        df['OWN_CAR_AGE'] = df['OWN_CAR_AGE'].fillna(0)
        df['app AMT_CREDIT / AMT_ANNUITY'] = df['AMT_CREDIT'] / df['AMT_ANNUITY']
        df['app EXT_SOURCE mean'] = df[['EXT_SOURCE_1', 'EXT_SOURCE_2', 'EXT_SOURCE_3']].mean(axis=1)
        df['app EXT_SOURCE_1 / DAYS_BIRTH'] = df['EXT_SOURCE_1'] / df['DAYS_BIRTH']
        df['app AMT_INCOME_TOTAL / 12 - AMT_ANNUITY'] = df['AMT_INCOME_TOTAL'] / 12. - df['AMT_ANNUITY']
        df['app AMT_INCOME_TOTAL / AMT_ANNUITY'] = df['AMT_INCOME_TOTAL'] / df['AMT_ANNUITY']
        df['app AMT_INCOME_TOTAL - AMT_GOODS_PRICE'] = df['AMT_INCOME_TOTAL'] - df['AMT_GOODS_PRICE']
        for col in ENCODED:
            values = _as_str(df[col])
            classes = np.unique(values.to_numpy(dtype=object).astype(str))
            df[col] = np.searchsorted(classes, values.to_numpy(dtype=object).astype(str))
        return df.fillna(0).drop(columns=[KEY])


class FoldVote(ClassifierMixin, BaseEstimator):
    """Cell 87: one classifier per fold, the mean of their predicted labels."""

    def __init__(self, estimator: Any = None, n_splits: int = 10, fold_seed: int = 42,
                 stopping_rounds: int = 50) -> None:
        self.estimator = estimator
        self.n_splits = n_splits
        self.fold_seed = fold_seed
        self.stopping_rounds = stopping_rounds

    def fit(self, X: pd.DataFrame, y: Any) -> "FoldVote":
        y = pd.Series(np.asarray(y), index=X.index)
        self.classes_ = np.unique(y)
        folds = StratifiedKFold(n_splits=self.n_splits, shuffle=True, random_state=self.fold_seed)
        self.models_ = []
        for train_idx, valid_idx in folds.split(X, y):
            train_x, train_y = X.iloc[train_idx], y.iloc[train_idx]
            valid_x, valid_y = X.iloc[valid_idx], y.iloc[valid_idx]
            clf = clone(self.estimator)
            clf.fit(train_x, train_y, eval_set=[(train_x, train_y), (valid_x, valid_y)],
                    eval_metric='auc',
                    callbacks=[lgb.early_stopping(self.stopping_rounds, verbose=False)])
            self.models_.append(clf)
        return self

    def score_vote(self, X: pd.DataFrame) -> np.ndarray:
        prediction = np.zeros(X.shape[0])
        for clf in self.models_:
            prediction += clf.predict(X)
        return prediction / self.n_splits

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        vote = self.score_vote(X)
        return np.column_stack([1 - vote, vote])

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.classes_[(self.score_vote(X) >= 0.5).astype(int)]


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    model = lgb.LGBMClassifier(**LGB_PARAMS, random_state=0, n_jobs=N_JOBS, verbose=-1)
    return Pipeline([("features", AuthorFeatures()), ("model", FoldVote(model))])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    train, held = frame.loc[~test], frame.loc[test]
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    prepare, model = pipeline[:-1], pipeline.steps[-1][1]
    features = prepare.fit_transform(pd.concat([train, held]).drop(columns=[TARGET]))
    model.fit(features.iloc[:len(train)], train[TARGET].to_numpy())
    scores = model.predict_proba(features.iloc[len(train):])[:, 1]
    metric = roc_auc_score(held[TARGET], scores)
    labels = kaggle.labels_at_share(scores, float(train[TARGET].mean()))
    return RunResult(float(metric), held.index.to_numpy(), labels)
