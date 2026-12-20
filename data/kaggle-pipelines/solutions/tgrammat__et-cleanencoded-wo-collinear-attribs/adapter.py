"""CES adapter: Kaggle kernel tgrammat/et-cleanencoded-wo-collinear-attribs (E70, 03.11.2026).

bnp-paribas-cardif-claims-management: whether a claim can be accelerated. The kernel's
script re-expressed as a scikit-learn Pipeline; the script itself is not executed. Line
numbers are those of et-cleanencoded-wo-collinear-attribs.py.

  prepare — ID and target dropped (l. 151–157); the author's hand-typed list of 43 float
            and 9 text columns "with no decisive influence on the target" dropped
            (l. 166–174, 24–26); then column by column (l. 31–55): a text column coded by
            pd.factorize on the training rows, the holdout through the same codes, gaps
            and unseen values -1; an int64 column likewise — and since the codes of a
            text column are int64, the second test (l. 41) codes a text column a second
            time, -1 included, as the author's loop does; gaps of a float column filled
            with its training mean (sklearn Imputer, l. 48–53). Collinear floats
            (l. 63–121, threshold 0.97, l. 185): pairwise correlations of the remaining
            float columns on the training rows and, apart, on the holdout rows; if the
            two patterns of |r| > 0.97 agree, every column in such a pair is dropped,
            else nothing is. Columns then go floats first, the others after in sorted
            order (l. 108–115). It uses no target; like the author's train/test pair it
            is computed on every row at once: the training part first, the holdout
            after (`first_part` rows).
  model   — ExtraTreesClassifier (800 trees, max_features 40, entropy, max_depth None,
            min_samples_split 2, min_samples_leaf 1, class_weight balanced_subsample,
            random_state 1; l. 126–135), fitted on all training rows (l. 137); the
            positive-class probability is the score (l. 141, 192).

The author's random_state 1 is replaced by the run's model seed, as every adapter's
random_state is. The author's n_jobs is the default 1; here CES_N_JOBS, which does not
change a seeded forest. Not carried over: progress prints and verbose=1, the unused
imports (csv, sqrt, log_loss; l. 1–8), the dtype lists never read (l. 160–162), the
submission file (l. 193–194). The drop list ignores a column that is already missing,
so that a PPS run without an MSS column (v22 is on the author's list) does not fail; on
the competition's frame every listed column is present and the result is the author's.

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
ROC AUC, predictions are labels at the training part's class share (20.10/5).
"""

import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "tgrammat/et-cleanencoded-wo-collinear-attribs"
COMPETITION = "bnp-paribas-cardif-claims-management"
TASK = "binary"
TARGET = "target"
METRIC = "roc_auc"
MSS_COLUMNS = ("v22", "v50", "v56")  # 20.10/4
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))

DROP_FLOAT = ['v1', 'v5', 'v9', 'v11', 'v13', 'v15', 'v16', 'v23', 'v25', 'v28', 'v29', 'v32', 'v35',
              'v42', 'v53', 'v54', 'v57', 'v59', 'v60', 'v67', 'v70', 'v77', 'v78', 'v82', 'v86', 'v89',
              'v90', 'v92', 'v94', 'v95', 'v96', 'v103', 'v104', 'v105', 'v111', 'v115', 'v117', 'v118',
              'v120', 'v122', 'v124', 'v126', 'v127']
DROP_CATEGORICAL = ['v22', 'v62', 'v72', 'v129', 'v3', 'v52', 'v112', 'v125', 'v74']
THRESHOLD = 0.97


def _is_text(column: pd.Series) -> bool:
    return column.dtype == object or pd.api.types.is_string_dtype(column)


def _clean_encode(train: pd.DataFrame, test: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    train = train.drop(columns=DROP_FLOAT + DROP_CATEGORICAL, errors="ignore")
    test = test.drop(columns=DROP_FLOAT + DROP_CATEGORICAL, errors="ignore")
    for col in train.columns:
        if _is_text(train[col]):
            codes, uniques = pd.factorize(train[col])
            train[col], test[col] = codes, uniques.get_indexer(test[col])
        if train[col].dtype == 'int64':
            codes, uniques = pd.factorize(train[col])
            train[col], test[col] = codes, uniques.get_indexer(test[col])
        if train[col].dtype == 'float64':
            imputer = SimpleImputer(strategy='mean').fit(train[[col]].to_numpy())
            train[col] = imputer.transform(train[[col]].to_numpy())[:, 0]
            test[col] = imputer.transform(test[[col]].to_numpy())[:, 0]
    return train, test


def _high_corrs(frame: pd.DataFrame) -> pd.DataFrame:
    corrs = frame.corr()
    return corrs[(abs(corrs) > THRESHOLD) & (corrs != 1)].notnull()


def _remove_collinear(train: pd.DataFrame, test: pd.DataFrame,
                      floats: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    train_mask, test_mask = _high_corrs(train[floats]), _high_corrs(test[floats])
    if not train_mask.equals(test_mask):
        return train, test
    collinear = pd.unique(np.concatenate([train_mask.index[train_mask[c]].to_numpy() for c in train_mask.columns]))
    kept = [c for c in floats if c not in set(collinear)]
    others = train.columns.difference(floats)
    return train[kept + list(others)], test[kept + list(others)]


class AuthorPrepare(BaseEstimator, TransformerMixin):
    """Lines 151–185 over every row: the training part is the first `first_part` rows."""

    def __init__(self, first_part: int = 0) -> None:
        self.first_part = first_part

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorPrepare":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.drop(columns=['ID'])
        cut = self.first_part or len(X)
        train, test = X.iloc[:cut].copy(), X.iloc[cut:].copy()
        floats = [c for c in X.columns if X[c].dtype == 'float64' and c not in DROP_FLOAT]
        train, test = _clean_encode(train, test)
        train, test = _remove_collinear(train, test, floats)
        return pd.concat([train, test])


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    model = ExtraTreesClassifier(n_estimators=800, max_features=40, criterion='entropy', max_depth=None,
                                 min_samples_split=2, min_samples_leaf=1, class_weight='balanced_subsample',
                                 random_state=1, n_jobs=N_JOBS)
    return Pipeline([("prepare", AuthorPrepare()), ("model", model)])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    train, held = frame.loc[~test], frame.loc[test]
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    if "prepare" in pipeline.named_steps:
        pipeline.set_params(prepare__first_part=len(train))
    prepare, model = pipeline[:-1], pipeline.steps[-1][1]
    features = prepare.fit_transform(pd.concat([train, held]).drop(columns=[TARGET]))
    model.fit(features.iloc[:len(train)], train[TARGET].to_numpy())
    probabilities = model.predict_proba(features.iloc[len(train):])[:, 1]
    metric = roc_auc_score(held[TARGET], probabilities)
    labels = kaggle.labels_at_share(probabilities, float(train[TARGET].mean()))
    return RunResult(float(metric), held.index.to_numpy(), labels)
