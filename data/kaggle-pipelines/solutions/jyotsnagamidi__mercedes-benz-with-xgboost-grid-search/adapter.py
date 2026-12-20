"""CES adapter: Kaggle kernel jyotsnagamidi/mercedes-benz-with-xgboost-grid-search (E70, 01.11.2026).

mercedes-benz-greener-manufacturing: the time a car spends on the test bench. The
notebook's final XGBoost model re-expressed as a scikit-learn Pipeline; the notebook is
not executed. Cell numbers are those of mercedes-benz-with-xgboost-grid-search.ipynb.

  zero_var — columns with zero variance on the training rows dropped (cells 7–11), from
             the test rows too (cells 140–141: the author writes out the list his train
             gave; here it is the list of the training part, which has X207, X259 and
             X260 constant besides his twelve).
  outlier  — the training row with the largest y among X0 == 'y' dropped (cell 28); its
             index label is left out, not renumbered, as the author's inplace drop does.
  rare     — X0, X1 and X5 categories with fewer than 100 rows become 'OT', X4 other than
             'd' becomes '~d' (cells 32–33, 39–40, 53–54, 59–60).
  labels   — every text column label encoded (cells 77–78).
  pca      — PCA(7) of the first nine columns after ID (X0–X8, X10) as C1–C7, in front of
             the other columns (cells 94, 119–120). The author's perform_pca joins the
             components back by index and then by ID: after the outlier drop the
             components of every later row land on the row before it, and the last
             training row gets none (NaN) — kept.
  model    — XGBRegressor(max_depth 4, min_child_weight 4, reg_lambda 100, gamma 150,
             otherwise defaults; cells 128–129) fitted on 75 % of the training rows,
             train_test_split random_state 10 (cell 122).

The author fits rare, labels and pca anew on the test table (cells 142–149: counts,
codes and components of the test rows themselves), so these steps learn nothing in fit
and compute everything from the rows they transform. On the holdout, a fifth of the
size of the competition's test, no X0 or X5 category reaches 100 rows, and both columns
become 'OT' for every holdout row; kept, it is the author's rule. The author sets no
XGBoost seed (default 0); here the model seed is given to it.

Not carried over: EDA, value counts and plots (cells 2–5, 8, 12–31 other than 28, 34–70
other than the transforms), the first PCA over all columns and the two trial models
(cells 86–99, 101–107, 110–117, 122's model), the grid search (cells 124–127, commented
out by the author, its result written into cell 128), training and validation scores and
feature importances (cells 130–134), the submission file (cells 151–154).

Today's pandas: strings as object columns, as the author's pandas read them, and the
category replacements assigned back (an inplace replace on a column no longer writes to
the frame under copy-on-write), as the E71 check gives the original (20.10/7).

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric R²
(the competition's), predictions are times.
"""

import os
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin, clone
from sklearn.decomposition import PCA
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBRegressor

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "jyotsnagamidi/mercedes-benz-with-xgboost-grid-search"
COMPETITION = "mercedes-benz-greener-manufacturing"
TASK = "regression"
TARGET = "y"
METRIC = "r2"
MSS_COLUMNS = ("X0", "X127", "X314")  # 20.10/4
SPLIT_SEED = kaggle.SPLIT_SEED
ID = "ID"

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))
RARE = ("X0", "X1", "X5")


def _as_object(X: pd.DataFrame) -> pd.DataFrame:
    return X.astype({c: object for c in X.columns if pd.api.types.is_string_dtype(X[c])})


class DropZeroVariance(BaseEstimator, TransformerMixin):
    def fit(self, X: pd.DataFrame, y: Any = None) -> "DropZeroVariance":
        var_df = pd.DataFrame(X.var(numeric_only=True), columns=['Variance'])
        self.drop_ = list(var_df[var_df.Variance == 0].index)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return X.drop(columns=self.drop_)


class DropOutlier(BaseEstimator):
    """Cell 28, a training-row filter: it needs y and leaves the test rows alone."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "DropOutlier":
        return self

    def fit_resample(self, X: pd.DataFrame, y: pd.Series) -> tuple[pd.DataFrame, pd.Series]:
        labels = (y[X.X0 == 'y']).sort_values(ascending=False)[:1].index.values
        return X.drop(labels=labels), y.drop(labels=labels)

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return X


class RareToOther(BaseEstimator, TransformerMixin):
    """Cells 32, 39, 53, 59, counted on the rows transformed (cells 142–145 on the test)."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "RareToOther":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = _as_object(X)
        for column in RARE:
            grp = df.groupby(column).aggregate(func='count')[ID].reset_index()
            df[column] = df[column].replace(to_replace=grp[grp[ID] < 100][column].values, value='OT')
        df['X4'] = df['X4'].replace(to_replace=df[df.X4 != 'd']['X4'].values, value='~d')
        return df


class LabelCodes(BaseEstimator, TransformerMixin):
    """Cell 77, fitted on the rows transformed (cell 147 on the test)."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "LabelCodes":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        x = _as_object(X)
        le = LabelEncoder()
        for i in x.select_dtypes(include="object").columns:
            le.fit(x[i])
            x[i] = le.transform(x[i])
        return x


class CategoryPCA(BaseEstimator, TransformerMixin):
    """Cell 119 as written, fitted on the rows transformed (cell 149 on the test)."""

    def __init__(self, n_components: int = 7, random_state: int = 0) -> None:
        self.n_components = n_components
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y: Any = None) -> "CategoryPCA":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df, x = X, X.drop(columns=[ID])
        pcaModel = PCA(n_components=self.n_components, random_state=self.random_state)
        pcaModel.fit(x.iloc[:, 0:9])
        names = [f'C{i + 1}' for i in range(self.n_components)]
        x_pca_c = pd.DataFrame(pcaModel.transform(x.iloc[:, 0:9]), columns=names)
        x_pca_c = pd.concat([x_pca_c, df.ID], axis=1)
        x_non_pca = pd.concat([x.iloc[:, 9:], df.ID], axis=1)
        x_pca = pd.merge(left=x_pca_c, right=x_non_pca, on='ID', how='inner')
        x_pca.drop(columns=['ID'], inplace=True)
        return x_pca


class HeldOutFit(RegressorMixin, BaseEstimator):
    """Cells 122 and 129: the model is fitted on 75 % of the rows it is given."""

    def __init__(self, estimator: Any = None, train_size: float = 0.75, split_state: int = 10) -> None:
        self.estimator = estimator
        self.train_size = train_size
        self.split_state = split_state

    def fit(self, X: pd.DataFrame, y: Any) -> "HeldOutFit":
        x_train, _, y_train, _ = train_test_split(
            X, y, random_state=self.split_state, train_size=self.train_size
        )
        self.estimator_ = clone(self.estimator).fit(x_train, y_train)
        return self

    def predict(self, X: pd.DataFrame) -> Any:
        return self.estimator_.predict(X)


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    xgb = XGBRegressor(max_depth=4, min_child_weight=4, reg_lambda=100, gamma=150,
                       random_state=0, n_jobs=N_JOBS)
    return Pipeline([
        ("zero_var", DropZeroVariance()),
        ("outlier", DropOutlier()),
        ("rare", RareToOther()),
        ("labels", LabelCodes()),
        ("pca", CategoryPCA()),
        ("model", HeldOutFit(estimator=xgb)),
    ])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    train, held = frame.loc[~test], frame.loc[test]
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    # Positions, as in the author's tables read from CSV: perform_pca joins by index.
    X = train.drop(columns=[TARGET]).reset_index(drop=True)
    y = train[TARGET].reset_index(drop=True)
    for _, step in pipeline.steps[:-1]:
        if hasattr(step, "fit_resample"):
            X, y = step.fit_resample(X, y)
        else:
            X = step.fit_transform(X, y)
    model = pipeline.steps[-1][1].fit(X, y)
    Xt = held.drop(columns=[TARGET]).reset_index(drop=True)
    for _, step in pipeline.steps[:-1]:
        Xt = step.transform(Xt)
    predicted = model.predict(Xt)
    return RunResult(float(r2_score(held[TARGET], predicted)), held.index.to_numpy(), predicted)
