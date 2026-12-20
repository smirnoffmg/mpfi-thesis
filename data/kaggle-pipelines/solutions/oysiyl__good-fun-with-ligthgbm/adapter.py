"""CES adapter: Kaggle kernel oysiyl/good-fun-with-ligthgbm (E70, 05.11.2026).

home-credit-default-risk: whether a client will have payment difficulties. The author's
script (good-fun-with-ligthgbm.py, a kernel script, so lines not cells) re-expressed as a
scikit-learn Pipeline; the script is not executed. Line numbers are those of original/.

  frame    — application_train as check-data built it (E65), joined with the author's
             per-client side aggregates (lines 43–48, 64–122), computed on the full Kaggle
             side tables exactly as the author does and stored as columns "<table>|<column>":
             bureau_balance status counts and month count/min/max joined to bureau (lines
             64–77), previous_application one-hot then client means plus nb_app (79–87),
             bureau one-hot then client means plus buro_count (89–96), POS_CASH and
             credit_card with NAME_CONTRACT_STATUS label-encoded over the whole side table
             and NUNIQUE_STATUS / NUNIQUE_STATUS2 assigned by index alignment (a
             client-indexed Series written into a RangeIndex frame, so row i gets the value
             of client id i — kept as written; 98–115), their client means (132–136),
             installments mean, max and min (117–122). The side tables hold no labels;
             they are the author's inputs, not fitted to anything, so they are columns of
             the frame (as in the accepted shivamb adapter). MSS disturbs application columns.
  features — the author's code over training and holdout rows at once (`first_part`
             marks the training rows), as the script does with train and test: one-hot
             of the application's text columns over both (lines 55–62), the seven left
             merges on SK_ID_CURR in the author's order with pandas' _x/_y suffixes
             (lines 125–145), then the columns with at least 80 % missing on the training
             rows dropped from both (lines 148–150).
  model    — five LGBMClassifier, one per KFold(5, shuffle, random_state 546789) fold of
             the training rows (lines 157–200): 10000 trees, lr 0.03, 34 leaves,
             colsample_bytree 0.9, subsample 0.8 (no bagging_freq, so no bags), max_depth
             8, reg_alpha 0.1, reg_lambda 0.1, min_split_gain 0.01, min_child_weight 250,
             early stopping after 200 rounds on the fold's held-out AUC and log loss;
             the holdout score is the mean of the five folds' probabilities at their best
             iteration (lines 189–190).

Seeds: the author leaves LightGBM's default seeds (data_random_seed 1, feature_fraction_seed
2, bagging_seed 3, drop_seed 4, objective_seed 5, extra_seed 6); run seed s adds s to each,
so seed 0 is the author's run. The fold seed 546789 is the author's and stays fixed.
The author also passes the training fold as an eval set; LightGBM 4 skips the training set
in early stopping, so it only adds printed scores and is not carried over.
Not carried over: the unused imports and sample_submission, out-of-fold AUC prints,
the feature-importance frames (lines 192–198, 208–212), the submission file (204–206).
The model gets a bare float matrix: LightGBM 4 refuses JSON characters in feature names.

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
ROC AUC, predictions are labels at the training part's class share (20.10/5).

Data: the competition's training frame as check-data built it (E65) with the side
aggregates, cached as <data_dir>/frame.parquet on first load.
"""

import gc
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, early_stopping
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "oysiyl/good-fun-with-ligthgbm"
COMPETITION = "home-credit-default-risk"
TASK = "binary"
TARGET = "TARGET"
METRIC = "roc_auc"
MSS_COLUMNS = ("DAYS_BIRTH", "DAYS_ID_PUBLISH", "DAYS_EMPLOYED")  # 20.10/4
MODEL_PARAMS = ("model__num_leaves", "model__max_depth")
SPLIT_SEED = kaggle.SPLIT_SEED
KEY = "SK_ID_CURR"
SEP = "|"
TABLES = ("prev", "buro", "pos", "cc", "pay_mean", "pay_max", "pay_min")
DEFAULT_SEEDS = {"data_random_seed": 1, "feature_fraction_seed": 2, "bagging_seed": 3,
                 "drop_seed": 4, "objective_seed": 5, "extra_seed": 6}

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))


def _side_tables(folder: Path) -> list[tuple[str, pd.DataFrame]]:
    """Lines 39–113 of the script, on the full Kaggle side tables; strings as object, as the author's pandas."""
    with pd.option_context("future.infer_string", False):
        buro_balance = pd.read_csv(folder / "bureau_balance.csv")
        buro_grouped_size = buro_balance.groupby('SK_ID_BUREAU')['MONTHS_BALANCE'].size()
        buro_grouped_max = buro_balance.groupby('SK_ID_BUREAU')['MONTHS_BALANCE'].max()
        buro_grouped_min = buro_balance.groupby('SK_ID_BUREAU')['MONTHS_BALANCE'].min()
        buro_counts = buro_balance.groupby('SK_ID_BUREAU')['STATUS'].value_counts(normalize=False)
        buro_counts_unstacked = buro_counts.unstack('STATUS')
        buro_counts_unstacked.columns = ['STATUS_0', 'STATUS_1', 'STATUS_2', 'STATUS_3', 'STATUS_4',
                                         'STATUS_5', 'STATUS_C', 'STATUS_X']
        buro_counts_unstacked['MONTHS_COUNT'] = buro_grouped_size
        buro_counts_unstacked['MONTHS_MIN'] = buro_grouped_min
        buro_counts_unstacked['MONTHS_MAX'] = buro_grouped_max
        del buro_balance, buro_counts
        gc.collect()

        buro = pd.read_csv(folder / "bureau.csv")
        buro = buro.join(buro_counts_unstacked, how='left', on='SK_ID_BUREAU')

        prev = pd.read_csv(folder / "previous_application.csv")
        prev_cat_features = [pcol for pcol in prev.columns if prev[pcol].dtype == 'object']
        prev = pd.get_dummies(prev, columns=prev_cat_features)
        avg_prev = prev.groupby('SK_ID_CURR').mean()
        cnt_prev = prev[['SK_ID_CURR', 'SK_ID_PREV']].groupby('SK_ID_CURR').count()
        avg_prev['nb_app'] = cnt_prev['SK_ID_PREV']
        del avg_prev['SK_ID_PREV']
        del prev
        gc.collect()

        buro_cat_features = [bcol for bcol in buro.columns if buro[bcol].dtype == 'object']
        buro = pd.get_dummies(buro, columns=buro_cat_features)
        avg_buro = buro.groupby('SK_ID_CURR').mean()
        avg_buro['buro_count'] = buro[['SK_ID_BUREAU', 'SK_ID_CURR']].groupby('SK_ID_CURR').count()['SK_ID_BUREAU']
        del avg_buro['SK_ID_BUREAU']
        del buro
        gc.collect()

        le = LabelEncoder()
        POS_CASH = pd.read_csv(folder / "POS_CASH_balance.csv")
        POS_CASH['NAME_CONTRACT_STATUS'] = le.fit_transform(POS_CASH['NAME_CONTRACT_STATUS'].astype(str))
        nunique_status = POS_CASH[['SK_ID_CURR', 'NAME_CONTRACT_STATUS']].groupby('SK_ID_CURR').nunique()
        nunique_status2 = POS_CASH[['SK_ID_CURR', 'NAME_CONTRACT_STATUS']].groupby('SK_ID_CURR').max()
        POS_CASH['NUNIQUE_STATUS'] = nunique_status['NAME_CONTRACT_STATUS']
        POS_CASH['NUNIQUE_STATUS2'] = nunique_status2['NAME_CONTRACT_STATUS']
        POS_CASH.drop(['SK_ID_PREV', 'NAME_CONTRACT_STATUS'], axis=1, inplace=True)
        avg_pos = POS_CASH.groupby('SK_ID_CURR').mean()
        del POS_CASH
        gc.collect()

        credit_card = pd.read_csv(folder / "credit_card_balance.csv")
        credit_card['NAME_CONTRACT_STATUS'] = le.fit_transform(credit_card['NAME_CONTRACT_STATUS'].astype(str))
        nunique_status = credit_card[['SK_ID_CURR', 'NAME_CONTRACT_STATUS']].groupby('SK_ID_CURR').nunique()
        nunique_status2 = credit_card[['SK_ID_CURR', 'NAME_CONTRACT_STATUS']].groupby('SK_ID_CURR').max()
        credit_card['NUNIQUE_STATUS'] = nunique_status['NAME_CONTRACT_STATUS']
        credit_card['NUNIQUE_STATUS2'] = nunique_status2['NAME_CONTRACT_STATUS']
        credit_card.drop(['SK_ID_PREV', 'NAME_CONTRACT_STATUS'], axis=1, inplace=True)
        avg_cc = credit_card.groupby('SK_ID_CURR').mean()
        del credit_card
        gc.collect()

        payments = pd.read_csv(folder / "installments_payments.csv")
        avg_payments = payments.groupby('SK_ID_CURR').mean()
        avg_payments2 = payments.groupby('SK_ID_CURR').max()
        avg_payments3 = payments.groupby('SK_ID_CURR').min()
        del avg_payments['SK_ID_PREV']
        del payments
        gc.collect()
    return list(zip(TABLES, (avg_prev, avg_buro, avg_pos, avg_cc, avg_payments, avg_payments2, avg_payments3)))


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    folder = Path(kaggle.frame_cli.DATA_DIR) / COMPETITION / "data"
    for tag, table in _side_tables(folder):
        table = table.add_prefix(tag + SEP)
        frame = frame.merge(table, left_on=KEY, right_index=True, how="left")
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


class AuthorFeatures(BaseEstimator, TransformerMixin):
    """Lines 49–55 and 117–143 over every row; `first_part` rows are the author's `data`."""

    def __init__(self, first_part: int = 0) -> None:
        self.first_part = first_part

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorFeatures":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        cut = self.first_part or len(X)
        application = X[[c for c in X.columns if SEP not in c]]
        categorical_features = [
            col for col in application.columns
            if application[col].dtype == 'object' or pd.api.types.is_string_dtype(application[col])
        ]
        df = pd.get_dummies(application, columns=categorical_features)
        for tag in TABLES:
            columns = [c for c in X.columns if c.startswith(tag + SEP)]
            side = X[[KEY, *columns]].rename(columns={c: c[len(tag) + 1:] for c in columns})
            df = df.merge(right=side, how='left', on=KEY)
        keep = df.iloc[:cut].isnull().mean() < 0.80
        df = df[df.columns[keep]]
        return df.drop(columns=[KEY])


class FoldLightGBM(ClassifierMixin, BaseEstimator):
    """Lines 147–174: one LGBMClassifier per fold, the folds' holdout probabilities averaged."""

    def __init__(self, num_leaves: int = 34, max_depth: int = 8, random_state: int = 0) -> None:
        self.num_leaves = num_leaves
        self.max_depth = max_depth
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y: Any) -> "FoldLightGBM":
        y = pd.Series(np.asarray(y))
        self.classes_ = np.unique(y)
        folds = KFold(n_splits=5, shuffle=True, random_state=546789)
        seeds = {k: v + self.random_state for k, v in DEFAULT_SEEDS.items()}
        self.models_ = []
        # LightGBM 4 refuses JSON characters in feature names ("Spouse, partner"); a bare
        # matrix keeps the same columns in order, as in the original's E71 patch.
        matrix = np.asarray(X, dtype=float)
        for trn_idx, val_idx in folds.split(matrix):
            trn_x, trn_y = matrix[trn_idx], y.iloc[trn_idx]
            val_x, val_y = matrix[val_idx], y.iloc[val_idx]
            clf = LGBMClassifier(
                n_estimators=10000, learning_rate=0.03, num_leaves=self.num_leaves,
                colsample_bytree=0.9, subsample=0.8, max_depth=self.max_depth, reg_alpha=.1,
                reg_lambda=.1, min_split_gain=.01, min_child_weight=250, silent=-1, verbose=-1,
                n_jobs=N_JOBS, **seeds,
            )
            clf.fit(trn_x, trn_y, eval_set=[(val_x, val_y)], eval_metric='auc',
                    callbacks=[early_stopping(200, verbose=False)])
            self.models_.append(clf)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        matrix = np.asarray(X, dtype=float)
        positive = np.zeros(len(X))
        for clf in self.models_:
            positive += clf.predict_proba(matrix, num_iteration=clf.best_iteration_)[:, 1] / len(self.models_)
        return np.column_stack([1 - positive, positive])

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.classes_[(self.predict_proba(X)[:, 1] >= 0.5).astype(int)]


def build_pipeline() -> Pipeline:
    return Pipeline([("features", AuthorFeatures()), ("model", FoldLightGBM())])


def scores(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Holdout mask and the positive-class scores of one run."""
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
