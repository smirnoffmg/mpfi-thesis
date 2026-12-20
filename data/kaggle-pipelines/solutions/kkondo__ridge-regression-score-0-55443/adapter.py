"""CES adapter: Kaggle kernel kkondo/ridge-regression-score-0-55443 (E70, 05.11.2026).

prudential-life-insurance-assessment: the risk class of a life insurance applicant. The
notebook's ridge regression re-expressed as a scikit-learn Pipeline; the notebook is not
executed. Cell numbers are those of ridge-regression-score-0-55443.ipynb.

  features — the author's four column groups (cell 4), each built over the training and
             test rows together, the training part first, the holdout after:
             categorical columns as strings, pd.get_dummies(drop_first=True) (cell 9);
             continuous (cell 13) and discrete (cell 17) columns each shifted to a positive
             minimum (+1e-10), Box-Cox with its maximum-likelihood lambda on the non-missing
             values, standardised by their mean and standard deviation, missing values set
             to 0; Medical_Keyword_1–47 as they are (cell 18); joined in the order
             continuous, discrete, categorical, dummy (cell 26).
  model    — Ridge(alpha=10.0) fitted on the training rows (cell 26); its prediction
             rounded and clipped to 1–8 (cell 26). Ridge on a dense matrix draws nothing,
             so the run's model seed changes nothing.

Not carried over: the plots (cells 7, 11, 15, 17, 19, 28 — cell 28 reads the author's
leaderboard dataset for a histogram), the alpha and column-set experiment on the first
40000/next 10000 rows (cell 22: its errors are only plotted; alpha 10 and "all data" are
typed into cell 26), and the submission file.

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
quadratic weighted kappa (the competition's), predictions are the classes.
"""

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.linear_model import Ridge
from sklearn.metrics import cohen_kappa_score
from sklearn.pipeline import Pipeline

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "kkondo/ridge-regression-score-0-55443"
COMPETITION = "prudential-life-insurance-assessment"
TASK = "ordinal"
TARGET = "Response"
METRIC = "quadratic_kappa"
MSS_COLUMNS = ("BMI", "Wt", "Medical_History_15")  # 20.10/4
SPLIT_SEED = kaggle.SPLIT_SEED

CATEGORICAL_COLUMNS = ["Product_Info_1", "Product_Info_2", "Product_Info_3", "Product_Info_5", "Product_Info_6",
                       "Product_Info_7", "Employment_Info_2", "Employment_Info_3", "Employment_Info_5", "InsuredInfo_1",
                       "InsuredInfo_2", "InsuredInfo_3", "InsuredInfo_4", "InsuredInfo_5", "InsuredInfo_6", "InsuredInfo_7",
                       "Insurance_History_1", "Insurance_History_2", "Insurance_History_3", "Insurance_History_4", "Insurance_History_7",
                       "Insurance_History_8", "Insurance_History_9", "Family_Hist_1", "Medical_History_2", "Medical_History_3",
                       "Medical_History_4", "Medical_History_5", "Medical_History_6", "Medical_History_7", "Medical_History_8",
                       "Medical_History_9", "Medical_History_11", "Medical_History_12", "Medical_History_13", "Medical_History_14",
                       "Medical_History_16", "Medical_History_17", "Medical_History_18", "Medical_History_19", "Medical_History_20",
                       "Medical_History_21", "Medical_History_22", "Medical_History_23", "Medical_History_25", "Medical_History_26",
                       "Medical_History_27", "Medical_History_28", "Medical_History_29", "Medical_History_30", "Medical_History_31",
                       "Medical_History_33", "Medical_History_34", "Medical_History_35", "Medical_History_36", "Medical_History_37",
                       "Medical_History_38", "Medical_History_39", "Medical_History_40", "Medical_History_41"]
CONTINUOUS_COLUMNS = ["Product_Info_4", "Ins_Age", "Ht", "Wt", "BMI",
                      "Employment_Info_1", "Employment_Info_4", "Employment_Info_6",
                      "Insurance_History_5", "Family_Hist_2", "Family_Hist_3", "Family_Hist_4", "Family_Hist_5"]
DISCRETE_COLUMNS = ["Medical_History_1", "Medical_History_10", "Medical_History_15", "Medical_History_24", "Medical_History_32"]
DUMMY_COLUMNS = ["Medical_Keyword_{}".format(i) for i in range(1, 48)]


def preproc_quantitatives(X: pd.Series) -> pd.Series:
    """Cell 13, as written."""
    Y = X.copy()
    not_missing = Y[~Y.isnull()].copy()
    not_missing = not_missing - np.min(not_missing) + 1e-10
    res = stats.boxcox(not_missing)
    Y[~Y.isnull()] = res[0]
    mu = np.mean(Y[~Y.isnull()])
    sigma = Y[~Y.isnull()].std()
    Y = (Y - mu) / sigma
    Y[Y.isnull()] = 0.0
    return Y


class AuthorFeatures(BaseEstimator, TransformerMixin):
    """Cells 4, 9, 13, 17, 26 over every row it is given, fitting nothing kept between calls."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorFeatures":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        categorical_data = X[CATEGORICAL_COLUMNS]
        continuous_data = X[CONTINUOUS_COLUMNS].copy()
        discrete_data = X[DISCRETE_COLUMNS].copy()
        dummy_data = X[DUMMY_COLUMNS]
        categorical_data = categorical_data.map(str)
        categorical_data = pd.get_dummies(categorical_data, drop_first=True)
        for col in continuous_data.columns:
            continuous_data[col] = preproc_quantitatives(continuous_data[col])
        for col in discrete_data.columns:
            discrete_data[col] = preproc_quantitatives(discrete_data[col])
        return pd.concat([continuous_data, discrete_data, categorical_data, dummy_data], axis=1)


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    return Pipeline([("features", AuthorFeatures()), ("model", Ridge(alpha=10.0, random_state=0))])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    train, held = frame.loc[~test], frame.loc[test]
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    prepare, model = pipeline[:-1], pipeline.steps[-1][1]
    features = prepare.fit_transform(pd.concat([train, held]).drop(columns=[TARGET]))
    model.fit(features.iloc[:len(train)], train[TARGET])
    z = model.predict(features.iloc[len(train):])
    z = np.round(z)
    z[z < 1] = 1
    z[z > 8] = 8
    z = z.astype(np.int64)
    metric = cohen_kappa_score(held[TARGET], z, weights="quadratic")
    return RunResult(float(metric), held.index.to_numpy(), z)
