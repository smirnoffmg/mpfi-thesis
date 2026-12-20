"""CES adapter: Kaggle kernel rionelslovesky/predicting-creditworthiness-a-glassbox-attempt (E70, 03.11.2026).

GiveMeSomeCredit: whether a borrower will be seriously delinquent within two years. The
notebook's single submission re-expressed as a scikit-learn Pipeline; the notebook is
not executed. Cell numbers are those of predicting-creditworthiness-a-glassbox-attempt.ipynb.

  rows   — the row number "Unnamed: 0" is dropped (cell 12) and every training row with
           a gap is dropped (cells 16, 35–36); done in `run`, before the pipeline.
  fill   — gaps of the predicted table in MonthlyIncome and NumberOfDependents take the
           mean of that very table (SimpleImputer fitted on it, cells 45–47); the
           training rows have no gaps left, so there it changes nothing.
  model  — the author's selection and refit (cells 21–41, 50–53, 63):
           train_test_split(test_size 0.2, random_state 1) of the training rows (cell 21);
           StandardScaler and PCA(3) fitted on its 80 % (cells 25, 27); two
           RandomizedSearchCV (n_iter 25, cv 5, default R² scoring) on that 80 %, of a
           RandomForestRegressor over n_estimators randint(50, 300), max_depth
           randint(10, 20), and of a GradientBoostingRegressor over n_estimators
           {50, 100, 150}, learning_rate {0.01, 0.1, 0.2}, max_depth {3, 5, 7} (cells
           29–30); each best estimator scored by ROC AUC of cross_val_predict(cv 5) on
           the 20 % (cell 30); the one with the higher AUC (the first on a tie, idxmax),
           its base estimator set to the best parameters (cell 32), is fitted on all
           training rows after a second StandardScaler and a second PCA(3) fitted on
           them (cells 37–41). The predicted table goes through the second scaler and
           the FIRST PCA (cells 50, 52: `pca`, not `pca2` — kept), the regressor
           predicts, and the prediction is clipped to [0, 1] (cell 63).

The author seeds neither the searches nor the two models (decision 01.11 (a)); here the
run's model seed is given to RandomForestRegressor, GradientBoostingRegressor and both
searches. The author's own split seed (1) stays fixed.

Not carried over: listing of input files and table previews (cells 0, 3, 5–7, 11, 14,
31, 43, 48, 57, 60–61, 64), the drop of the empty target column of cs-test (cell 9; the
holdout has no target column), the submission file (cells 55–59, 66).

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
ROC AUC, predictions are labels at the training part's class share (20.10/5).
"""

import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import randint
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin, clone
from sklearn.decomposition import PCA
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import RandomizedSearchCV, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "rionelslovesky/predicting-creditworthiness-a-glassbox-attempt"
COMPETITION = "GiveMeSomeCredit"
TASK = "binary"
TARGET = "SeriousDlqin2yrs"
METRIC = "roc_auc"
MSS_COLUMNS = (  # 20.10/4
    "RevolvingUtilizationOfUnsecuredLines",
    "NumberOfTimes90DaysLate",
    "NumberOfTime30-59DaysPastDueNotWorse",
)
# The two searched regressors are built inside fit; the search settings are what PPS can move.
MODEL_PARAMS = ("n_iter", "cv")
SPLIT_SEED = kaggle.SPLIT_SEED
ID = "Unnamed: 0"
AUTHOR_SPLIT_SEED = 1
FILLED = ("MonthlyIncome", "NumberOfDependents")

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))


class OwnMeanFill(BaseEstimator, TransformerMixin):
    """Cells 45–47: each column's gaps take the mean of the very table being filled."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "OwnMeanFill":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = X.copy()
        for column in FILLED:
            if out[column].isna().any():
                imputer = SimpleImputer(missing_values=np.nan, strategy="mean")
                imputer.fit(out[[column]])
                out[column] = imputer.transform(out[[column]])[:, 0]
        return out


def _candidates(random_state: int) -> dict[str, dict[str, Any]]:
    return {
        "Random Forest": {
            "model": RandomForestRegressor(random_state=random_state),
            "params": {"n_estimators": randint(50, 300), "max_depth": randint(10, 20)},
        },
        "Gradient Boosting": {
            "model": GradientBoostingRegressor(random_state=random_state),
            "params": {"n_estimators": [50, 100, 150], "learning_rate": [0.01, 0.1, 0.2],
                       "max_depth": [3, 5, 7]},
        },
    }


class SearchedRegressor(RegressorMixin, BaseEstimator):
    """Cells 21–41, 50–53, 63: pick forest or boosting by AUC on a 20 % split, refit on all rows."""

    def __init__(self, n_iter: int = 25, cv: int = 5, n_components: int = 3,
                 split_seed: int = AUTHOR_SPLIT_SEED, random_state: int = 0) -> None:
        self.n_iter = n_iter
        self.cv = cv
        self.n_components = n_components
        self.split_seed = split_seed
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y: Any) -> "SearchedRegressor":
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2,
                                                            random_state=self.split_seed)
        sc = StandardScaler()
        X_train = sc.fit_transform(X_train)
        X_test = sc.transform(X_test)
        self.pca_ = PCA(n_components=self.n_components)
        X_train = self.pca_.fit_transform(X_train)
        X_test = self.pca_.transform(X_test)

        models = _candidates(self.random_state)
        results = []
        for model_name, model_info in models.items():
            search = RandomizedSearchCV(model_info["model"], model_info["params"], n_iter=self.n_iter,
                                        cv=self.cv, n_jobs=N_JOBS, random_state=self.random_state)
            search.fit(X_train, y_train)
            y_pred_cv = cross_val_predict(search.best_estimator_, X_test, y_test, cv=self.cv)
            results.append({"Model": model_name, "Best Parameters": search.best_params_,
                            "AUC": roc_auc_score(y_test, y_pred_cv)})
        results_df = pd.DataFrame(results)
        best = results_df.loc[results_df["AUC"].idxmax()]
        self.chosen_ = str(best["Model"])
        self.regressor_ = clone(models[self.chosen_]["model"]).set_params(**best["Best Parameters"])

        self.sc2_ = StandardScaler()
        whole = self.sc2_.fit_transform(X)
        whole = PCA(n_components=self.n_components).fit_transform(whole)
        self.regressor_.fit(whole, y)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        # The second scaler and the first PCA, as cells 50 and 52 do.
        projected = self.pca_.transform(self.sc2_.transform(X))
        return np.clip(self.regressor_.predict(projected), 0, 1)


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    return Pipeline([("fill", OwnMeanFill()), ("model", SearchedRegressor())])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    train = frame.loc[~test].drop(columns=[ID]).dropna()
    pipeline.fit(train.drop(columns=[TARGET]), train[TARGET])
    scores = pipeline.predict(frame.loc[test].drop(columns=[ID, TARGET]))
    metric = roc_auc_score(frame.loc[test, TARGET], scores)
    labels = kaggle.labels_at_share(scores, float(frame.loc[~test, TARGET].mean()))
    return RunResult(float(metric), frame.index[test].to_numpy(), labels)
