"""CES adapter: Kaggle kernel quillquill/fork-of-financial-score-card-lr (E70, 20.10.2026).

GiveMeSomeCredit: whether a borrower will be seriously delinquent within two years. A
scorecard: the notebook's model re-expressed as a scikit-learn Pipeline; the notebook is
not executed. Cell numbers are those of fork-of-financial-score-card-lr.ipynb.

  fill  — gaps in NumberOfDependents take the integer part of the column's mean, gaps in
          MonthlyIncome its mean (cells 6, 38); the author takes the means of whatever
          table he fills, the training rows when training and the test rows when
          predicting, and so does this step.
  woe   — each feature cut at the boundaries of an entropy decision tree with at most six
          leaves and 5 % of rows per leaf, from the column's minimum to its maximum, and
          replaced by the weight of evidence of its bin (cells 10, 12, 13, 18, 21).
  model — LogisticRegression(random_state 2021) on the weights of evidence (cell 24).

Training follows the author: duplicate rows dropped (cell 6), the gaps filled, 70 % of
the rows kept by train_test_split(random_state 2021) for the bins and the model, the
other 30 % used only for his printed scores (cell 9), rows whose value falls outside
the bins dropped (cell 20). For prediction a weight of evidence that falls outside the
bins takes the column's most frequent weight (cell 39); the author does so for the
three columns his test file left empty, and here for every column, as any column can
be empty on another holdout. Not carried over: EDA and correlation (cells 5, 7), the
unused SMOTE resample (cell 8), plots, and the score card in points (cells 30–37),
which the prediction does not use.

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
ROC AUC, predictions are labels at the training part's class share (20.10/5).
"""

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "quillquill/fork-of-financial-score-card-lr"
COMPETITION = "GiveMeSomeCredit"
TASK = "binary"
TARGET = "SeriousDlqin2yrs"
METRIC = "roc_auc"
MSS_COLUMNS = (  # 20.10/4
    "RevolvingUtilizationOfUnsecuredLines",
    "NumberOfTimes90DaysLate",
    "NumberOfTime30-59DaysPastDueNotWorse",
)
SPLIT_SEED = kaggle.SPLIT_SEED
ID = "Unnamed: 0"
AUTHOR_SPLIT_SEED = 2021


class OwnMeanFill(BaseEstimator, TransformerMixin):
    """Cells 6 and 38: gaps take the means of the very table being filled."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "OwnMeanFill":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = X.copy()
        out["NumberOfDependents"] = out["NumberOfDependents"].fillna(int(out["NumberOfDependents"].mean()))
        out["MonthlyIncome"] = out["MonthlyIncome"].fillna(out["MonthlyIncome"].mean())
        return out


def _boundary(x: pd.Series, y: pd.Series, random_state: int, nan: float = -999.0) -> list[float]:
    values = x.fillna(nan).to_numpy()
    clf = DecisionTreeClassifier(criterion='entropy', max_leaf_nodes=6, min_samples_leaf=0.05,
                                 random_state=random_state)
    clf.fit(values.reshape(-1, 1), y.to_numpy())
    tree = clf.tree_
    inner = [tree.threshold[i] for i in range(tree.node_count) if tree.children_left[i] != tree.children_right[i]]
    return [values.min(), *sorted(inner), values.max() + 0.0000000001]


class WoeBins(BaseEstimator, TransformerMixin):
    """Cells 10–21: tree bins per feature, each value replaced by its bin's weight of evidence."""

    def __init__(self, random_state: int = 0) -> None:
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y: Any) -> "WoeBins":
        y = pd.Series(np.asarray(y), index=X.index)
        self.boundary_, self.woe_ = {}, {}
        for col in X.columns:
            boundary = _boundary(X[col], y, self.random_state)
            bins = pd.cut(X[col].fillna(-999.0), bins=boundary, right=False)
            grouped = pd.DataFrame({"y": y, "bins": bins}).groupby("bins", observed=False)["y"]
            good = grouped.apply(lambda s: (s == 0).sum())
            bad = grouped.apply(lambda s: (s == 1).sum())
            self.boundary_[col] = boundary
            self.woe_[col] = np.log((good / good.sum()) / (bad / bad.sum()))
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return pd.DataFrame(
            {col: pd.cut(X[col], self.boundary_[col], right=False).map(self.woe_[col]).astype(float)
             for col in self.boundary_},
            index=X.index,
        )


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    return Pipeline([("fill", OwnMeanFill()), ("woe", WoeBins()),
                     ("model", LogisticRegression(random_state=AUTHOR_SPLIT_SEED))])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    steps = [step for _, step in pipeline.steps[:-1]]
    model = pipeline.steps[-1][1]
    # The author fills gaps on the whole training table before his 70/30 split (cells 6, 9).
    before = [s for s in steps if isinstance(s, OwnMeanFill)]
    after = [s for s in steps if not isinstance(s, OwnMeanFill)]

    def through(chain: list[Any], X: pd.DataFrame, y: Any = None, fit: bool = False) -> pd.DataFrame:
        for step in chain:
            X = step.fit_transform(X, y) if fit else step.transform(X)
        return X

    train = through(before, frame.loc[~test].drop(columns=[ID]).drop_duplicates(), fit=True)
    x_train, _, y_train, _ = train_test_split(
        train.drop(columns=[TARGET]), train[TARGET], test_size=0.3, random_state=AUTHOR_SPLIT_SEED
    )
    woe = through(after, x_train, y_train, fit=True)
    kept = woe.notna().all(axis=1).to_numpy()
    model.fit(woe[kept], y_train[kept])
    held_woe = through(after, through(before, frame.loc[test].drop(columns=[ID, TARGET])))
    for col in held_woe.columns:
        if held_woe[col].isna().any():
            held_woe[col] = held_woe[col].fillna(held_woe[col].value_counts().index[0])
    probabilities = model.predict_proba(held_woe)[:, 1]
    metric = roc_auc_score(frame.loc[test, TARGET], probabilities)
    labels = kaggle.labels_at_share(probabilities, float(frame.loc[~test, TARGET].mean()))
    return RunResult(float(metric), frame.index[test].to_numpy(), labels)
