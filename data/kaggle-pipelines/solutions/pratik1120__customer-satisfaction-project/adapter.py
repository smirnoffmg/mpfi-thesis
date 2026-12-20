"""CES adapter: Kaggle kernel pratik1120/customer-satisfaction-project (E70, 03.11.2026).

santander-customer-satisfaction: whether a customer is unsatisfied. The notebook's
gradient boosting model re-expressed as an imblearn Pipeline; the notebook is not
executed. Cell numbers are those of customer-satisfaction-project.ipynb.

  prepare — -999999 and 9999999999 replaced by 0 in every column (cells 18–19); dropped:
            ID, columns of zero variance on the training rows (cells 22–23), columns
            equal to an earlier one (cell 24, `df_train.T.duplicated()`), and columns whose
            absolute correlation with an earlier column of the training table reaches 0.95
            (cell 25, upper triangle of `df_train.corr()`), all found on the training part
            and applied to both parts (cell 26). The author's tables carry ID and TARGET
            while these are found; ID stays in the table here as it does there, TARGET is
            the last column, so it can flag only itself, which cell 26 keeps out.
  smote   — SMOTE(sampling_strategy="minority") over every training row (cell 53).
  model   — on the oversampled rows: train_test_split(test_size 0.2, random_state 10)
            (cell 55); a RandomForestClassifier(100 trees, max_depth 5) on the 80 % part,
            permutation importance by accuracy on the 20 % part (n_repeats 30,
            random_state 0), features kept where mean − 2·std > 0, in the order of
            importance (cells 59, 61–62); max_depth of GradientBoostingClassifier(100 trees,
            learning_rate 1.0, random_state 10) chosen among 2…12 by mean 5-fold
            cross-validated accuracy on the 80 % part, the first best on ties (cell 75); the
            chosen model fitted on the 80 % part and predicting the selected columns of the
            test table (cells 62, 86).

The notebook fits six models (cells 64–75) and writes a submission for each (cell 86);
the conclusions (cell 87) and cell 81 name gradient boosting the best, and that model is
carried over (21.10/1). Not carried over: EDA and plots (cells 8–51, 54, 56), the
evaluation tables (cells 58, 77–79), the other five models (cells 64–73), the false
positive rate and importance of the best model (cells 81–84), the submission files.

The author seeds neither SMOTE nor the forest of cell 61 (decision 01.11 a): both take the
run's model seed, and so does the boosting, which the author seeds with 10, the
author's seed here. The split (10) and permutation importance (0) keep the author's
constants. Today's scikit-learn refuses a float max_depth; the author's np.linspace
depths are whole numbers, passed as int (20.10/7), as in the original's check.

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
ROC AUC on the boosting's probabilities, predictions are labels at the training part's
class share (20.10/5).

Data: the competition's training frame as check-data built it (E65), cached as
<data_dir>/frame.parquet on first load.
"""

import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import cross_validate, train_test_split

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "pratik1120/customer-satisfaction-project"
COMPETITION = "santander-customer-satisfaction"
TASK = "binary"
TARGET = "TARGET"
METRIC = "roc_auc"
MSS_COLUMNS = ("var15", "saldo_medio_var5_hace2", "saldo_medio_var5_ult1")  # 20.10/4
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))
DEPTHS = np.linspace(2, 12, 11)


class AuthorDrop(BaseEstimator, TransformerMixin):
    """Cells 18–26: extreme values to zero, then constant, duplicate and correlated columns out."""

    def __init__(self, cor_threshold: float = 0.95) -> None:
        self.cor_threshold = cor_threshold

    @staticmethod
    def _extreme(X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()
        for col in df.columns:
            df[col] = df[col].replace(-999999, 0)
            df[col] = df[col].replace(9999999999, 0)
        return df

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorDrop":
        df = self._extreme(X)
        low_var = [c for c in df.columns if df[c].var() <= 0]
        duplicated = list(df.columns[list(df.T.duplicated())])
        matrix = df.corr().abs()
        selected = matrix.where(np.triu(np.ones(matrix.shape), k=1).astype(bool))
        correlated = [c for c in selected.columns if any(selected[c] >= self.cor_threshold)]
        drop: list[str] = []
        for col in ["ID", *low_var, *duplicated, *correlated]:
            if col not in drop:
                drop.append(col)
        self.dropped_ = drop
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return self._extreme(X).drop(columns=self.dropped_)


class SelectedBoosting(ClassifierMixin, BaseEstimator):
    """Cells 55, 59–62 and 75: split, permutation-importance selection, depth search, boosting."""

    def __init__(self, n_estimators: int = 100, learning_rate: float = 1.0,
                 random_state: int = 10, split_seed: int = 10, importance_seed: int = 0) -> None:
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.random_state = random_state
        self.split_seed = split_seed
        self.importance_seed = importance_seed

    def _boosting(self, depth: int) -> GradientBoostingClassifier:
        return GradientBoostingClassifier(n_estimators=self.n_estimators, learning_rate=self.learning_rate,
                                          max_depth=depth, random_state=self.random_state)

    def fit(self, X: pd.DataFrame, y: Any) -> "SelectedBoosting":
        self.classes_ = np.unique(y)
        x_train, x_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=self.split_seed)
        forest = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=self.random_state,
                                        n_jobs=N_JOBS)
        forest.fit(x_train, y_train)
        r = permutation_importance(forest, x_val, y_val, n_repeats=30, random_state=self.importance_seed,
                                   scoring="accuracy")
        self.columns_ = [x_val.columns[i] for i in r.importances_mean.argsort()[::-1]
                         if r.importances_mean[i] - 2 * r.importances_std[i] > 0]
        x_train = x_train[self.columns_]
        scores = []
        for d in DEPTHS:
            cval = cross_validate(self._boosting(int(d)), x_train, y_train, scoring="accuracy", cv=5,
                                  n_jobs=N_JOBS)
            scores.append(np.mean(cval["test_score"]))
        self.depth_ = int(DEPTHS[scores.index(max(scores))])
        self.model_ = self._boosting(self.depth_).fit(x_train, y_train)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return self.model_.predict_proba(X[self.columns_])

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.model_.predict(X[self.columns_])


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    return Pipeline([("prepare", AuthorDrop()),
                     ("smote", SMOTE(sampling_strategy="minority", random_state=10)),
                     ("model", SelectedBoosting())])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    features = frame.drop(columns=[TARGET])
    pipeline.fit(features.loc[~test], frame.loc[~test, TARGET])
    probabilities = pipeline.predict_proba(features.loc[test])[:, 1]
    metric = roc_auc_score(frame.loc[test, TARGET], probabilities)
    labels = kaggle.labels_at_share(probabilities, float(frame.loc[~test, TARGET].mean()))
    return RunResult(float(metric), frame.index[test].to_numpy(), labels)
