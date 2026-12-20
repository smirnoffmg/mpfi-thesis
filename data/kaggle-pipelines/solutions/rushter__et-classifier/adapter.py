"""CES adapter: Kaggle kernel rushter/et-classifier (E70, 01.11.2026).

bnp-paribas-cardif-claims-management: whether a claim can be accelerated. The kernel's
script re-expressed as a scikit-learn Pipeline; the script itself is not executed. Line
numbers are those of et-classifier.py.

  prepare — ID, target and the author's 31 columns (v8, v23, ... v128) dropped (l. 22–27).
            For each of the listed numeric columns still present (l. 30–50): values
            that round to 0 at five decimals set to 0, then the column multiplied by
            1/d, where d is the most frequent gap between neighbouring sorted distinct
            values, rounded to 8 decimals and above 1e-6 (find_denominator, l. 11–19),
            taken over the training and holdout rows together before the zeroing, as the
            author's train/test concatenation `vs` does (l. 40). Text columns coded by
            pd.factorize on the training rows, the holdout through the same codes, gaps
            and unseen values -1; gaps in numeric columns -999 (l. 52–67).
  model   — ExtraTreesClassifier (1000 trees, max_features 50, entropy, min_samples_split 4,
            max_depth 35, min_samples_leaf 2), fitted on all training rows (l. 72–75);
            the positive-class probability is the score (l. 78, 81).

The denominators use no target; the codes and the -999 fill are fitted on the training
part only, as the author's are. Like the author's concatenation, `prepare` is fitted on
every row at once: the training part first, the holdout after (`first_part` rows).

The author sets no random_state, so the forest is unseeded; here it gets the run's model
seed (decision of 01.11, a). The author's n_jobs is -1; here CES_N_JOBS, which does not
change a seeded forest. pd.rolling_apply (removed from pandas; l. 17) is the first difference
of the sorted values, written as Series.diff (20.10/7). Not carried over: imports never used
(numpy, csv, DecisionTreeClassifier, ensemble; l. 4–8), progress prints, the submission
file (l. 81).

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
ROC AUC, predictions are labels at the training part's class share (20.10/5).
"""

import os
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "rushter/et-classifier"
COMPETITION = "bnp-paribas-cardif-claims-management"
TASK = "binary"
TARGET = "target"
METRIC = "roc_auc"
MSS_COLUMNS = ("v22", "v50", "v56")  # 20.10/4
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))
DROPPED = ['ID', 'v8', 'v23', 'v25', 'v31', 'v36', 'v37', 'v46', 'v51', 'v53', 'v54', 'v63', 'v73', 'v75', 'v79',
           'v81', 'v82', 'v89', 'v92', 'v95', 'v105', 'v107', 'v108', 'v109', 'v110', 'v116', 'v117', 'v118',
           'v119', 'v123', 'v124', 'v128']
NUM_VARS = ['v1', 'v2', 'v4', 'v5', 'v6', 'v7', 'v9', 'v10', 'v11',
            'v12', 'v13', 'v14', 'v15', 'v16', 'v17', 'v18', 'v19', 'v20',
            'v21', 'v26', 'v27', 'v28', 'v29', 'v32', 'v33', 'v34', 'v35', 'v38',
            'v39', 'v40', 'v41', 'v42', 'v43', 'v44', 'v45', 'v48', 'v49', 'v50',
            'v55', 'v57', 'v58', 'v59', 'v60', 'v61', 'v62', 'v64', 'v65', 'v67',
            'v68', 'v69', 'v70', 'v72', 'v76', 'v77', 'v78', 'v80', 'v83', 'v84',
            'v85', 'v86', 'v87', 'v88', 'v90', 'v93', 'v94', 'v96', 'v97', 'v98',
            'v99', 'v100', 'v101', 'v102', 'v103', 'v104', 'v106', 'v111', 'v114',
            'v115', 'v120', 'v121', 'v122', 'v126', 'v127', 'v129', 'v130', 'v131']


def find_denominator(df: pd.DataFrame, col: str) -> float:
    vals = df[col].dropna().sort_values().round(8)
    vals = vals.diff()
    vals = vals[vals > 0.000001]
    return float(vals.value_counts().idxmax())


class AuthorPrepare(BaseEstimator, TransformerMixin):
    def __init__(self, first_part: int = 0) -> None:
        self.first_part = first_part

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorPrepare":
        kept = X.drop(columns=DROPPED, errors='ignore')
        self.denominators_ = {c: find_denominator(kept, c) for c in NUM_VARS if c in kept.columns}
        train = kept.iloc[:self.first_part or len(kept)]
        self.codes_ = {
            c: pd.factorize(train[c])[1]
            for c in train.columns
            if not pd.api.types.is_numeric_dtype(train[c])
        }
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = X.drop(columns=DROPPED, errors='ignore').copy()
        for c, denominator in self.denominators_.items():
            out.loc[out[c].round(5) == 0, c] = 0
            out[c] *= 1/denominator
        for column, uniques in self.codes_.items():
            out[column] = uniques.get_indexer(out[column])
        return out.fillna(-999)


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    model = ExtraTreesClassifier(n_estimators=1000, max_features=50, criterion='entropy', min_samples_split=4,
                                 max_depth=35, min_samples_leaf=2, n_jobs=N_JOBS)
    return Pipeline([("prepare", AuthorPrepare()), ("model", model)])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    train, held = frame.loc[~test], frame.loc[test]
    if "prepare" in pipeline.named_steps:
        pipeline.set_params(prepare__first_part=len(train))
    prepare, model = pipeline[:-1], pipeline.steps[-1][1]
    prepare.fit(pd.concat([train, held]).drop(columns=[TARGET]))
    model.fit(prepare.transform(train.drop(columns=[TARGET])), train[TARGET].to_numpy())
    probabilities = model.predict_proba(prepare.transform(held.drop(columns=[TARGET])))[:, 1]
    metric = roc_auc_score(held[TARGET], probabilities)
    labels = kaggle.labels_at_share(probabilities, float(train[TARGET].mean()))
    return RunResult(float(metric), frame.index[test].to_numpy(), labels)
