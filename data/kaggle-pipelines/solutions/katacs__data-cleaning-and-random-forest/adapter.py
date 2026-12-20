"""CES adapter: Kaggle kernel katacs/data-cleaning-and-random-forest (E70, 03.11.2026).

costa-rican-household-poverty-prediction: the poverty level of a household, scored on
heads of household. The notebook's random forest re-expressed as an imblearn Pipeline;
the notebook is not executed. Cell numbers are those of the .ipynb, counted from 0.

  target — in a household whose members carry different targets, every member who is
           not its head takes the target of the head (cells 69–74); training part only,
           the holdout's labels never reach the model (decision 02.11 c).
  clean  — the author's cleaning, the same for the training rows (cells 14, 29, 40–43,
           50, 57, 67) and for the test rows (data_cleaning, cell 76): dependency as the
           square root of SQBdependency, edjefe/edjefa merged into edjefx, the gaps of
           meaneduc and SQBmeaned filled with the mean schooling of the household's
           rows that lack it, v2a1, v18q1 and rez_esc gaps as 0; then Id, idhogar,
           edjefe and edjefa dropped (cells 83, 97). It works on the table it is given,
           row by row and household by household, so it is fitted on nothing.
  under  — three quarters of the rows with Target 4 dropped at random (cell 80).
  model  — GridSearchCV (5-fold, accuracy) of a RandomForestClassifier() with the
           library defaults over n_estimators 40–60 (cells 87–89), fitted on 80 % of the
           undersampled rows, train_test_split(test_size 0.2) (cell 84); the other 20 %
           only feed the author's printed report (cells 90–94). The refitted best forest
           predicts the test rows (cell 98).

The author seeds neither the undersampling, the split nor the forest (decision 01.11 a):
here the run's model seed is given to all three, and the original of the E71 check gets
fixed seeds for its two runs.

Not carried over: EDA and printed tables (cells 2–75 where they only display), plots
(cells 78–81), the classification report, confusion matrix and grid scores (cells
90–94), the submission file (cells 99–101).

Evaluation: the competition's holdout is a fifth of the households, whole (20.10/9);
macro F1 and predictions on its heads of household, as the competition scores them.
The forest predicts every person alike, so predicting heads alone gives the same labels.
"""

import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from imblearn.pipeline import Pipeline
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import GridSearchCV, train_test_split

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "katacs/data-cleaning-and-random-forest"
COMPETITION = "costa-rican-household-poverty-prediction"
TASK = "ordinal"
TARGET = "Target"
GROUP = "idhogar"
METRIC = "macro_f1"
MSS_COLUMNS = ("meaneduc", "SQBmeaned", "SQBdependency")  # 20.10/4, group key excluded
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))
GRID = {"n_estimators": list(range(40, 61, 1))}
DROPPED = ["Id", "idhogar", "edjefe", "edjefa"]


def head_targets(train: pd.DataFrame) -> pd.Series:
    """Cells 69–74: members of a household with mixed targets take the head's target."""
    target = train[TARGET].copy()
    mixed = train.groupby(GROUP)[TARGET].transform("nunique") > 1
    heads = train[train["parentesco1"] == 1].groupby(GROUP)[TARGET].first()
    fix = mixed & (train["parentesco1"] != 1)
    target[fix] = train.loc[fix, GROUP].map(heads).to_numpy()
    if target.isna().any():
        raise ValueError("a household with mixed targets has no head (the author's cell 74 fails too)")
    return target.astype(train[TARGET].dtype)


class AuthorCleaning(BaseEstimator, TransformerMixin):
    """Cell 76 (data_cleaning) with the drops of cells 83 and 97."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorCleaning":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        data = X.copy()
        data["dependency"] = np.sqrt(data["SQBdependency"])
        data["rez_esc"] = data["rez_esc"].fillna(0)
        data["v18q1"] = data["v18q1"].fillna(0)
        data["v2a1"] = data["v2a1"].fillna(0)
        edjefe, edjefa = data["edjefe"].astype(object), data["edjefa"].astype(object)
        conditions = [
            (edjefe == "no") & (edjefa == "no"),
            (edjefe == "yes") & (edjefa == "no"),
            (edjefe == "no") & (edjefa == "yes"),
            (edjefe != "no") & (edjefe != "yes") & (edjefa == "no"),
            (edjefe == "no") & (edjefa != "no"),
        ]
        choices = [0, 1, 1, edjefe, edjefa]
        data["edjefx"] = np.select(conditions, choices).astype(int)
        missing = data["meaneduc"].isnull()
        household_mean = data[missing].groupby(GROUP)["escolari"].transform("mean")
        data.loc[missing, "meaneduc"] = household_mean
        data.loc[missing, "SQBmeaned"] = household_mean * household_mean
        return data.drop(columns=DROPPED)


class UndersampleFour(BaseEstimator):
    """Cell 80: a share `frac` of the rows with Target 4 dropped at random."""

    def __init__(self, frac: float = 0.75, random_state: int = 0) -> None:
        self.frac = frac
        self.random_state = random_state

    def fit_resample(self, X: pd.DataFrame, y: Any) -> tuple[pd.DataFrame, pd.Series]:
        y = pd.Series(np.asarray(y), index=X.index)
        dropped = y[y == 4].sample(frac=self.frac, random_state=self.random_state).index
        keep = ~X.index.isin(dropped)
        return X[keep], y[keep]


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    search = GridSearchCV(RandomForestClassifier(random_state=0), GRID, cv=5, n_jobs=N_JOBS)
    return Pipeline([("clean", AuthorCleaning()), ("under", UndersampleFour()), ("model", search)])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed, group=GROUP)
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    train, held = frame.loc[~test], frame.loc[test]
    steps = [step for _, step in pipeline.steps[:-1]]
    before = [s for s in steps if not hasattr(s, "fit_resample")]
    samplers = [s for s in steps if hasattr(s, "fit_resample")]
    model = pipeline.steps[-1][1]

    def through(X: pd.DataFrame, fit: bool = False) -> pd.DataFrame:
        for step in before:
            X = step.fit_transform(X) if fit else step.transform(X)
        return X

    # The author cleans the training table, undersamples, then splits 80/20 (cells 76–84).
    X, y = through(train.drop(columns=[TARGET]), fit=True), head_targets(train)
    for sampler in samplers:
        X, y = sampler.fit_resample(X, y)
    x_fit, _, y_fit, _ = train_test_split(X, y, test_size=0.2, random_state=model_seed)
    model.fit(x_fit, y_fit)
    heads = (held["parentesco1"] == 1).to_numpy()
    predicted = model.predict(through(held.drop(columns=[TARGET]))[heads])
    metric = f1_score(held[TARGET].to_numpy()[heads], predicted, average="macro")
    return RunResult(float(metric), held.index[heads].to_numpy(), predicted)
