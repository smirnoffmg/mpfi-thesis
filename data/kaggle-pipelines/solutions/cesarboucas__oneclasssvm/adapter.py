"""CES adapter: Kaggle kernel cesarboucas/oneclasssvm (E70 rules, full transfer 06.11.2026).

bosch-production-line-performance: whether a part fails quality control. The kernel's
script re-expressed as a scikit-learn Pipeline; the script itself is not executed. Line
numbers are those of original/oneclasssvm.py.

  load     — the shared frame holds train_numeric only; the author also reads 18 date
             columns of train_date (`cols[0]`, l. 17–30). Each is the part's own value,
             so they are joined by Id once at load and kept as frame columns, in the
             order of train_date (the order pandas gives `usecols`).
  read     — the first NROWS = 50000 rows of each file (l. 13, 113–133): the training
             part in frame order, the holdout likewise (all of its 20000 rows). Date
             and numeric columns are read as float32, Id as the index, and joined with
             `pd.merge(how='right')`, date columns first, Response last; the duplicated
             names of `cols[1]` (L3_S32_F3850, L3_S30_F3569, L3_S29_F3407) count once.
  features — `train.columns[1:-1]` (l. 155): every column but the first date column
             (L3_S29_D3474; the author's slice was meant to skip Id, which is already
             the index) and Response: 17 date and 91 numeric columns.
  fill     — the training rows' gaps take the training means (l. 152), the holdout's
             gaps take the holdout's own means (l. 227).
  scale    — `preprocessing.scale` of the Response == 0 training rows (l. 159) and,
             separately, of the holdout by its own mean and deviation (l. 229).
  model    — OneClassSVM(rbf, gamma 'auto', nu = positives / training rows read,
             l. 164, 169, 195–197), fitted on a random 75 % of the Response == 0 rows
             (`train_test_split(test_size=0.25)`, l. 161, unseeded by the author: here
             the model seed, 01.11 a).

The author submits `formatBin(clf.predict(X_test))`, an outlier as 1 (l. 233–234); its
file write is behind `if NROWS > 10000000000` (l. 239–241), which never holds, so the test
prediction is the model's output (02.11 d). The competition is scored here by ROC AUC,
so the score is the outlier side of the decision function, −decision_function, whose
sign is the author's label.

Not carried over: the validation of l. 200–217 (prediction on the held-out 25 % of the
inliers and the unscaled positives, MCC printed; nothing of it reaches the test
prediction), the unused loader loadSet2 (l. 99–111), the commented-out Imputer and the pickling.

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
ROC AUC, predictions are labels at the training part's class share (20.10/5).
"""

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn import preprocessing, svm
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from ces_runner import kaggle
from ces_runner.adapter import RunResult
from kaggle_frame import cli as frame_cli

NAME = "cesarboucas/oneclasssvm"
COMPETITION = "bosch-production-line-performance"
TASK = "binary"
TARGET = "Response"
METRIC = "roc_auc"
MSS_COLUMNS = ("L1_S24_F1316", "L1_S25_F2877", "L1_S24_F1255")  # 20.10/4
# The OneClassSVM lives inside the wrapper; mpfi moves its tolerance by name (PPS).
MODEL_PARAMS = ("tol",)
SPLIT_SEED = kaggle.SPLIT_SEED

NROWS = 50000
DATE_COLS = ['L3_S29_D3474',
             'L3_S30_D3496', 'L3_S30_D3506',
             'L3_S30_D3501', 'L3_S30_D3516',
             'L3_S30_D3511',
             'L3_S32_D3852',
             'L3_S33_D3856', 'L3_S33_D3858',
             'L3_S37_D3942',
             'L3_S37_D3943', 'L3_S37_D3945',
             'L3_S37_D3947', 'L3_S37_D3949',
             'L3_S37_D3951', 'L3_S38_D3953',
             'L3_S38_D3957', 'L3_S38_D3961']
NUMERIC_COLS = ['L0_S4_F109', 'L0_S15_F403', 'L0_S13_F354',
                'L1_S24_F1846', 'L1_S24_F1695', 'L1_S24_F1632', 'L1_S24_F1604',
                'L1_S24_F1723', 'L1_S24_F1844', 'L1_S24_F1842',
                'L2_S26_F3106', 'L2_S26_F3036', 'L2_S26_F3113', 'L2_S26_F3073',
                'L3_S29_F3407', 'L3_S29_F3376', 'L3_S29_F3324', 'L3_S29_F3382', 'L3_S29_F3479',
                'L3_S30_F3704', 'L3_S30_F3774', 'L3_S30_F3554',
                'L3_S32_F3850', 'L3_S32_F3850',
                'L3_S33_F3855', 'L3_S33_F3857', 'L3_S33_F3865',
                'L3_S37_F3944', 'L3_S37_F3946', 'L3_S37_F3948', 'L3_S37_F3950',
                'L3_S38_F3956', 'L3_S38_F3960', 'L3_S38_F3952',
                'L3_S30_F3604', 'L3_S30_F3749', 'L0_S0_F20', 'L3_S30_F3559', 'L3_S30_F3819', 'L3_S29_F3321',
                'L3_S29_F3373', 'L3_S30_F3569', 'L3_S30_F3569', 'L3_S30_F3579', 'L3_S30_F3639', 'L3_S29_F3449',
                'L3_S36_F3918', 'L3_S30_F3609', 'L3_S30_F3574', 'L3_S29_F3354', 'L3_S30_F3759', 'L0_S6_F122',
                'L3_S30_F3664', 'L3_S30_F3534', 'L0_S1_F24', 'L3_S29_F3342', 'L0_S7_F138', 'L2_S26_F3121',
                'L3_S30_F3744', 'L3_S30_F3799', 'L3_S33_F3859', 'L3_S30_F3784', 'L3_S30_F3769', 'L2_S26_F3040',
                'L3_S30_F3804', 'L0_S5_F114', 'L0_S12_F336', 'L0_S9_F170', 'L3_S29_F3330', 'L3_S29_F3351',
                'L3_S29_F3339', 'L3_S29_F3427', 'L3_S30_F3829', 'L0_S0_F22', 'L3_S30_F3589', 'L3_S30_F3494',
                'L3_S29_F3421', 'L3_S29_F3327', 'L0_S5_F116', 'L3_S29_F3318', 'L3_S30_F3524', 'L3_S29_F3379',
                'L3_S29_F3333', 'L3_S29_F3455', 'L3_S29_F3430', 'L3_S30_F3529', 'L0_S0_F0', 'L3_S30_F3754',
                'L3_S36_F3920', 'L0_S3_F96', 'L3_S29_F3407', 'L3_S29_F3473', 'L3_S29_F3476', 'L3_S30_F3674']


def _read(X: pd.DataFrame, y: Any = None) -> pd.DataFrame:
    """l. 113–133: the first NROWS rows, date columns merged onto numeric ones, as float32."""
    head = X.iloc[:NROWS]
    index = pd.Index(head['Id'].to_numpy(dtype=np.float32), name='Id')
    dates = [c for c in X.columns if c in set(DATE_COLS)]
    numeric = [c for c in X.columns if c in set(NUMERIC_COLS)]
    date_part = pd.DataFrame({c: head[c].to_numpy(dtype=np.float32) for c in dates}, index=index)
    numeric_part = pd.DataFrame({c: head[c].to_numpy(dtype=np.float32) for c in numeric}, index=index)
    if y is not None:
        numeric_part[TARGET] = np.asarray(y)[:NROWS].astype(np.float32)
    return pd.merge(date_part, numeric_part, how='right', left_index=True, right_index=True)


class AuthorOneClassSVM(ClassifierMixin, BaseEstimator):
    """l. 149–197 (fit) and l. 225–234 (the test rows)."""

    def __init__(self, random_state: int = 0, tol: float = 1e-3) -> None:
        self.random_state = random_state
        self.tol = tol

    def fit(self, X: pd.DataFrame, y: Any) -> "AuthorOneClassSVM":
        self.classes_ = np.array([0, 1])
        train = _read(X, y)
        train.fillna(train.mean(), inplace=True)
        self.features_ = train.columns[1:-1]
        inliers = preprocessing.scale(train[train.Response == 0][self.features_].values)
        X_train, _ = train_test_split(inliers, test_size=0.25, random_state=self.random_state)
        p_nu = train[train.Response == 1][self.features_].values.shape[0] / train.shape[0]
        self.svm_ = svm.OneClassSVM(nu=p_nu, kernel='rbf', gamma='auto', tol=self.tol).fit(X_train)
        return self

    def outlier_score(self, X: pd.DataFrame) -> np.ndarray:
        test = _read(X)
        test.fillna(test.mean(), inplace=True)
        X_test = preprocessing.scale(test[self.features_].values)
        return -self.svm_.decision_function(X_test)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """The author's labels: formatBin(clf.predict(X_test)), an outlier as 1."""
        test = _read(X)
        test.fillna(test.mean(), inplace=True)
        X_test = preprocessing.scale(test[self.features_].values)
        return (self.svm_.predict(X_test).astype(int) - 1) // -2


def _date_columns(ids: pd.Series) -> pd.DataFrame:
    path = frame_cli.DATA_DIR / COMPETITION / "data/train_date.csv.zip"
    wanted = set(ids)
    parts = [chunk[chunk['Id'].isin(wanted)]
             for chunk in pd.read_csv(path, usecols=['Id', *DATE_COLS], chunksize=100_000)]
    return pd.concat(parts).set_index('Id').reindex(ids.to_numpy())


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    dates = _date_columns(frame['Id']).set_axis(frame.index)
    frame = pd.concat([frame, dates], axis=1)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    return Pipeline([("model", AuthorOneClassSVM())])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    train, held = frame.loc[~test], frame.loc[test]
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    pipeline.fit(train.drop(columns=[TARGET]), train[TARGET].to_numpy())
    scores = pipeline.steps[-1][1].outlier_score(held.drop(columns=[TARGET]))
    rows = held.index.to_numpy()[:NROWS]
    metric = roc_auc_score(held[TARGET].to_numpy()[:NROWS], scores)
    labels = kaggle.labels_at_share(scores, float(train[TARGET].mean()))
    return RunResult(float(metric), rows, labels)
