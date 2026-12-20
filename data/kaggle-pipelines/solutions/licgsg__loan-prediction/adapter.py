"""CES adapter: Kaggle kernel licgsg/loan-prediction (E70, 03.11.2026).

loan-default-prediction: the loss on a loan, 0–100, scored by MAE. The notebook's last
submission, combined.csv (cell 18), re-expressed as a scikit-learn Pipeline; the notebook
is not executed. Cell numbers are those of loan-prediction.ipynb.

  prepare — cell 2 and the PCA of cell 4, on the training part and the holdout together, as
            the author concatenates train and test (cell 2): the numeric columns of the
            training table (the text columns — the huge integers of f137, f138, … — are
            dropped), without id and loss; gaps filled with the column means over all rows;
            StandardScaler fitted on all rows; PCA keeping 0.99 of the variance
            (svd_solver 'auto', random_state None as written) fitted on all rows. Stateless:
            `transform` does all of it on the rows it is given, the training part first.
  model   — `GatedLasso`, cells 7, 9 and 18:
            LassoCV(alphas=logspace(-5, 1, 20), max_iter=100, cv=5, random_state=0) fitted on
            15000 training rows drawn by DataFrame.sample (cell 7);
            DecisionTreeClassifier(max_depth=10, min_samples_split=2, min_samples_leaf=1,
            criterion='entropy') fitted on 5000 training rows drawn by DataFrame.sample, the
            loss label-encoded (cell 9);
            prediction = where(tree's code == 0, 0, Lasso's prediction) (cell 18): the tree
            decides whether the loss is the smallest class (0), the Lasso gives the amount.
            The author leaves both samples and the tree unseeded; they take the model seed
            (decision 01.11 (a)); the E71 original takes random_state 0 (author run) and 1
            (noise run) in the same three places.

Which model: the notebook writes four submissions and names none (cells 14, 16, 17, 18);
the last one from the protocol's libraries is cell 18 (21.10/1). Cell 14 is a torch network
and is not carried over (transfer impossible for it; it reads the target as a feature, since
cell 6 adds `loss` to combined_data before cell 12 takes all its columns). Cell 16 predicts
with `clf_xgb_final`, which the notebook never defines: it fails with NameError on any data;
skipped in the E71 original, nothing to carry over.

Not carried over: displays (cell 1), the plotted PCA scree (cell 3), the train-score helper
and its calls (cells 5, 8, 10), the models that no submission of cell 18 uses (RidgeCV,
ElasticNetCV, XGBRegressor of cell 7; GaussianNB, KNN, random forest, AdaBoost, bagged KNN,
XGBClassifier of cell 9), the network (cells 11–14), the other submissions (cells 16, 17),
submission files (cell 15).

On today's libraries (20.10/7): the author's pandas read the huge integers as object; the
frame keeps them as text, taken here as the author's object columns and dropped. f466 is
uint64 in the frame and float64 in a CSV read; both become the same float64 here.

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`, regression,
not stratified), metric MAE, as the competition scores it; predictions are the submitted
losses.

Data: the competition's training frame as check-data built it (E65), cached as
<data_dir>/frame.parquet on first load; its columns of integers too large for int64 are
kept as text (the same frame as the other loan-default-prediction adapters).
"""

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin
from sklearn.decomposition import PCA
from sklearn.linear_model import LassoCV
from sklearn.metrics import mean_absolute_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "licgsg/loan-prediction"
COMPETITION = "loan-default-prediction"
TASK = "regression"
TARGET = "loss"
METRIC = "mae"
MSS_COLUMNS = ("f465", "f530", "f658")  # 20.10/4
# The Lasso and the tree are built in fit, out of mpfi's sight.
MODEL_PARAMS = ("max_depth", "n_lasso", "n_tree")
SPLIT_SEED = kaggle.SPLIT_SEED


class AuthorPrepare(BaseEstimator, TransformerMixin):
    """Cells 2 and 4 on every row given: numeric columns, mean fill, scaling, PCA 0.99."""

    def __init__(self, variance: float = 0.99) -> None:
        self.variance = variance

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorPrepare":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        numeric = [
            c for c in X.columns
            if c not in ("id", TARGET) and pd.api.types.is_numeric_dtype(X[c])
        ]
        combined = X[numeric].astype(np.float64)
        combined = combined.fillna(combined.mean())
        combined = pd.DataFrame(StandardScaler().fit(combined).transform(combined))
        pca = PCA(copy=True, iterated_power='auto', n_components=self.variance, random_state=None,
                  svd_solver='auto', tol=0.0, whiten=False)
        pca.fit(combined)
        return pd.DataFrame(pca.fit_transform(combined))


class GatedLasso(RegressorMixin, BaseEstimator):
    """Cells 7, 9, 18: a tree says whether the loss is 0, a Lasso says how much it is."""

    def __init__(self, n_lasso: int = 15000, n_tree: int = 5000, max_depth: int = 10,
                 random_state: int = 0) -> None:
        self.n_lasso = n_lasso
        self.n_tree = n_tree
        self.max_depth = max_depth
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y: Any) -> "GatedLasso":
        X = X.reset_index(drop=True)
        y = pd.Series(np.asarray(y), index=X.index)
        rows = X.sample(n=self.n_lasso, random_state=self.random_state).index
        self.lasso_ = LassoCV(alphas=np.logspace(-5, 1, 20), max_iter=100, cv=5,
                              random_state=0).fit(X.loc[rows], y.loc[rows])
        rows = X.sample(n=self.n_tree, random_state=self.random_state).index
        codes = LabelEncoder().fit_transform(y.loc[rows])
        self.tree_ = DecisionTreeClassifier(max_depth=self.max_depth, min_samples_split=2,
                                            min_samples_leaf=1, criterion='entropy',
                                            random_state=self.random_state).fit(X.loc[rows], codes)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        reg = self.lasso_.predict(X)
        clf = self.tree_.predict(X)
        return np.where(clf == 0, clf, reg)


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    # Integers past 2**64 (f137, f138, …) are read as Python ints, which parquet cannot
    # hold; they are kept as their text.
    for column in frame.columns[frame.dtypes == object]:
        frame[column] = frame[column].map(lambda v: v if pd.isna(v) else str(v)).astype("str")
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    return Pipeline([("prepare", AuthorPrepare()), ("model", GatedLasso())])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    train, held = frame.loc[~test], frame.loc[test]
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    prepare, model = pipeline[:-1], pipeline.steps[-1][1]
    features = prepare.fit_transform(pd.concat([train, held]).drop(columns=[TARGET]))
    fit_rows, held_rows = features.iloc[:len(train)], features.iloc[len(train):]
    model.fit(fit_rows, train[TARGET].to_numpy())
    predicted = model.predict(held_rows.reset_index(drop=True))
    metric = float(mean_absolute_error(held[TARGET], predicted))
    return RunResult(metric, held.index.to_numpy(), np.asarray(predicted))
