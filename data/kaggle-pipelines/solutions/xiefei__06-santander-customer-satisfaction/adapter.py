"""CES adapter: Kaggle kernel xiefei/06-santander-customer-satisfaction (E70, 06.11.2026).

santander-customer-satisfaction: whether a customer is unsatisfied. The notebook's
submitted model re-expressed as a scikit-learn Pipeline; the notebook is not executed.
Cell numbers are those of 06-santander-customer-satisfaction.ipynb (code cells counted
with the markdown ones, as nbformat numbers them).

  features — the author's cleaning and feature code, kept as written, on the training
             part (`train`, with TARGET) and the holdout (`test`) side by side, as the
             notebook does: columns of zero variance (cell 22), of 99th percentile 0
             (cell 24) and duplicates by `Series.equals` (cell 27), decided on train;
             var3 -999999 → 2 (cell 47); `var15_below_23` (cell 57); var15 cut into the
             5 equal-width bins of train (cells 59–60); log of var38 (cell 74); log of the
             nonzero values of imp_trans_var37_ult1 and saldo_medio_var13_corto_ult3
             (cells 100, 116); counts of zero and nonzero values per row and per keyword
             imp/saldo/num/ind (cells 152–154); `average_col` — for every column with
             50 < nunique ≤ 210 on train, the mean of each imp/saldo feature per value of
             that column, computed by each frame on its own rows (cells 157–159);
             columns with |corr| ≤ 0.001 to TARGET dropped, then one of each pair with
             |corr| > 0.95 (cells 163–164, on train); StandardScaler fitted on train
             (cells 186–187, the "normal" data set). ID and TARGET dropped (cell 193).
  model    — LGBMClassifier (binary, lr 0.01, 1000 trees, colsample_bytree 0.5, subsample
             0.8, reg_alpha 0.3, max_depth 7, scale_pos_weight 1, random_state 42 in the
             author's run; cell 223), fitted on 85 % of the training rows with early
             stopping after 50 rounds on binary_logloss and AUC of the other 15 %
             (cells 193, 224); the split is stratified and drawn from numpy's global
             generator, which the author seeds with 13154 (cell 12), so it is fixed at
             13154. The score is its probability of the positive class (cells 234, 238:
             `best_model = model_lgb`, the "normal" submission).

Not carried over (nothing of it reaches the submission): EDA prints and plots; the log,
one-hot and response-encoded variants of the data (cells 167–184) and their scaling;
logistic regression, decision tree, random forest and XGBoost with their searches and
validation AUCs (cells 195–221, 230–231); feature importances (cells 235–236).

Behaviour on today's libraries (20.10/7), the same as the E71 check gives the original:
`train['var3'].replace(-999999, 2, inplace=True)` is a no-op under pandas 3
Copy-on-Write, so the replacement is written as an assignment; LightGBM 4 takes early
stopping as a callback, and the sklearn wrapper predicts with the best iteration.
`subsample` without `subsample_freq` draws no bags; the seed reaches the column sample.

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
ROC AUC, predictions are labels at the training part's class share (20.10/5).

Data: the competition's training frame as check-data built it (E65), cached as
<data_dir>/frame.parquet on first load.
"""

import itertools
import os
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "xiefei/06-santander-customer-satisfaction"
COMPETITION = "santander-customer-satisfaction"
TASK = "binary"
TARGET = "TARGET"
METRIC = "roc_auc"
MSS_COLUMNS = ("var15", "saldo_medio_var5_hace2", "saldo_medio_var5_ult1")  # 20.10/4
# The LightGBM settings live inside the wrapper; mpfi moves them by name (PPS).
MODEL_PARAMS = ("max_depth", "colsample_bytree")
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))


def _drop_filtered(train: pd.DataFrame, test: pd.DataFrame) -> None:
    for col in train.columns:  # cell 22
        if train[col].var() == 0:
            del train[col]
            del test[col]
    for col in train.columns:  # cell 24
        if np.percentile(train[col], 99) == 0:
            del train[col]
            del test[col]
    remove = []  # cell 27
    for f1, f2 in itertools.combinations(train.columns, 2):
        if (f1 not in remove) & (f2 not in remove):
            if train[f1].equals(train[f2]):
                remove.append(f1)
    train.drop(remove, axis=1, inplace=True)
    test.drop(remove, axis=1, inplace=True)


def _transform_columns(train: pd.DataFrame, test: pd.DataFrame) -> None:
    train['var3'] = train['var3'].replace(-999999, 2)  # cell 47 (20.10/7)
    test['var3'] = test['var3'].replace(-999999, 2)
    for df in [train, test]:  # cell 57
        df['var15_below_23'] = np.zeros(df.shape[0], dtype=int)
        df.loc[df['var15'] < 23, 'var15_below_23'] = 1
    _, bins = pd.cut(train['var15'].values, 5, retbins=True)  # cells 59–60
    train['var15'] = pd.cut(train['var15'].values, bins, labels=False)
    test['var15'] = pd.cut(test['var15'].values, bins, labels=False)
    for df in [train, test]:  # cell 74
        df['var38'] = np.log(df['var38']).values
    for col in ['imp_trans_var37_ult1', 'saldo_medio_var13_corto_ult3']:  # cells 100, 116
        for df in [train, test]:
            df.loc[df[col] != 0, col] = np.log(df.loc[df[col] != 0, col])


def _add_counts(train: pd.DataFrame, test: pd.DataFrame) -> None:
    col = [k for k in train.columns if k != 'TARGET']  # cell 152
    for df in [train, test]:
        df['no_zeros'] = (df.loc[:, col] == 0).sum(axis=1).values
        df['no_nonzeros'] = (df.loc[:, col] != 0).sum(axis=1).values
    for k in ['imp', 'saldo', 'num', 'ind']:  # cells 153–154
        col = [c for c in train.columns if k in c]
        for df in [train, test]:
            df['no_zeros_' + k] = (df.loc[:, col] == 0).sum(axis=1).values
            df['no_nonzeros_' + k] = (df.loc[:, col] != 0).sum(axis=1).values


def _average_col(col: str, features: list[str], train: pd.DataFrame, test: pd.DataFrame) -> None:
    """Cell 157: each frame takes the means over its own rows."""
    for df in [train, test]:
        unique_values = df[col].unique()
        for feature in features:
            avg_value = []
            for value in unique_values:
                avg = df.loc[df[col] == value, feature].mean()
                avg_value.append(avg)
            avg_dict = dict(zip(unique_values, avg_value))
            new_col = 'avg_' + col + '_' + feature
            df[new_col] = np.zeros(df.shape[0])
            for value in unique_values:
                df.loc[df[col] == value, new_col] = avg_dict[value]


def _remove_corr_var(train: pd.DataFrame, test: pd.DataFrame, target_threshold: float = 10**-3,
                     within_threshold: float = 0.95) -> None:
    """Cell 163 (numpy 2 has `np.bool` again, so it runs as written)."""
    corr = train.drop("ID", axis=1).corr().abs()
    corr_target = pd.DataFrame(corr['TARGET']).sort_values(by='TARGET')
    feat_df = corr_target[(corr_target['TARGET']) <= target_threshold]
    for df in [train, test]:
        df.drop(feat_df.index, axis=1, inplace=True)
    corr.sort_values(by='TARGET', ascending=False, inplace=True)
    corr = corr.reindex(columns=corr.index)
    corr.drop('TARGET', axis=1, inplace=True)
    corr.drop('TARGET', axis=0, inplace=True)
    corr.drop(feat_df.index, axis=1, inplace=True)
    corr.drop(feat_df.index, inplace=True)
    upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(np.bool))
    column = [col for col in upper.columns if any(upper[col] > within_threshold)]
    for df in [train, test]:
        df.drop(column, axis=1, inplace=True)


def author_features(train: pd.DataFrame, test: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Cells 22–193 on the "normal" path: (X_train with TARGET, X_test)."""
    _drop_filtered(train, test)
    _transform_columns(train, test)
    X_train, X_test = train.copy(), test.copy()  # cell 150
    _add_counts(X_train, X_test)
    features = [i for i in X_train.columns  # cell 158, precedence as written
                if (('imp' in i) | (('saldo' in i)) & ('no_zeros' not in i))]
    columns = [i for i in X_train.columns
               if (X_train[i].nunique() <= 210) & (X_train[i].nunique() > 50)]
    for col in columns:  # cell 159
        _average_col(col, features, X_train, X_test)
    _remove_corr_var(X_train, X_test)
    col = [i for i in X_train.columns if (i != 'TARGET') & (i != 'ID')]  # cells 186–187
    scaler = StandardScaler()
    X_train[col] = scaler.fit_transform(X_train[col])
    X_test[col] = scaler.transform(X_test[col])
    return X_train, X_test


class AuthorFeatures(BaseEstimator, TransformerMixin):
    """The notebook's features over training rows (with TARGET) followed by holdout rows."""

    def __init__(self, first_part: int = 0) -> None:
        self.first_part = first_part

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorFeatures":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        cut = self.first_part or len(X)
        train = X.iloc[:cut].reset_index(drop=True)
        train = train.assign(**{TARGET: train[TARGET].astype("int64")})
        test = X.iloc[cut:].drop(columns=[TARGET]).reset_index(drop=True)
        X_train, X_test = author_features(train, test)
        return pd.concat([X_train.drop(['ID', 'TARGET'], axis=1), X_test.drop('ID', axis=1)],
                         ignore_index=True)


class EarlyStoppedLightGBM(ClassifierMixin, BaseEstimator):
    """Cells 193, 223–224: LightGBM stopping early on a stratified 15 % of its rows."""

    def __init__(self, random_state: int = 0, split_seed: int = 13154, max_depth: int = 7,
                 colsample_bytree: float = 0.5) -> None:
        self.random_state = random_state
        self.split_seed = split_seed
        self.max_depth = max_depth
        self.colsample_bytree = colsample_bytree

    def fit(self, X: pd.DataFrame, y: Any) -> "EarlyStoppedLightGBM":
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        X_train, X_val, y_train, y_val = train_test_split(
            X, y, stratify=y, test_size=0.15, random_state=self.split_seed
        )
        self.model_ = lgb.LGBMClassifier(n_jobs=N_JOBS, scale_pos_weight=1., learning_rate=0.01,
                                         colsample_bytree=self.colsample_bytree, subsample=0.8,
                                         objective='binary', n_estimators=1000, reg_alpha=0.3,
                                         max_depth=self.max_depth, random_state=self.random_state,
                                         verbose=-1)
        self.model_.fit(X_train, y_train, eval_set=[(X_train, y_train), (X_val, y_val)],
                        eval_metric=['binary_logloss', 'auc'],
                        callbacks=[lgb.early_stopping(50, verbose=False)])
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return self.model_.predict_proba(X)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.model_.predict(X)


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    return Pipeline([("features", AuthorFeatures()), ("model", EarlyStoppedLightGBM())])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    train, held = frame.loc[~test], frame.loc[test]
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded, features__first_part=len(train))
    prepare, model = pipeline[:-1], pipeline.steps[-1][1]
    features = prepare.fit_transform(pd.concat([train, held.drop(columns=[TARGET])]))
    model.fit(features.iloc[:len(train)], train[TARGET].to_numpy())
    probabilities = model.predict_proba(features.iloc[len(train):])[:, 1]
    metric = roc_auc_score(held[TARGET], probabilities)
    labels = kaggle.labels_at_share(probabilities, float(train[TARGET].mean()))
    return RunResult(float(metric), held.index.to_numpy(), labels)
