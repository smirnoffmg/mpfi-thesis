"""CES adapter: Kaggle kernel anokas/sparse-xgboost-starter-2-26857 (E70, 20.10.2026).

talkingdata-mobile-user-demographics: the 12 gender-age groups of a phone's owner.
The kernel's script re-expressed as a scikit-learn Pipeline; the script itself is not
executed. Line numbers are those of sparse-xgboost-starter-2-26857.py.

  features — one-hot phone brand (l. 30–38), one-hot brand+model string (l. 40–48),
             binary bag of the apps seen in the device's events (l. 50–66) and of those
             apps' labels (l. 68–89), stacked sparse (l. 91–92). The author fits the
             encoders on train and test devices together; here they see the training
             part only. A category met only outside it gets no column, which for a
             linear model equals the author's column with weight zero.
  model    — xgboost gblinear, multi:softprob, eta 0.005, lambda 3, alpha 2, up to 1000
             rounds, early stopping after 25 on mlogloss (l. 98–121). The author stops on
             the first fold of a shuffled 10-fold StratifiedKFold (random_state 4242) of
             his training rows (l. 108); here the same fold is taken of the training part.

Not carried over: the EDA imports, the submission file (l. 123–127), the commented
alpha search (l. 129–133). n_events, a feature of the competition frame, the author
does not use.

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
mlogloss, predictions are the argmax group. gblinear's only randomness is the order
of parallel coordinate updates; with one thread the model seed changes nothing, so
the churn floor between seeds is zero by construction.

Data: the competition's training frame as check-data built it (E65), plus per-device
app and label bags from app_events.csv.zip
(sha256 ffc451310e367970e6cfc2cc9759c66c065f67d2d5160ca69574fd6636392cfa),
events.csv.zip (f7ad2b09dfa78bf8cb8e1e230db901fa834ea1099a10b3f03c6c27ec39574a96) and
app_labels.csv.zip (02832ff916a0f2f7a20ed85460ff4f983a5bb94de44f2a47e7ee419201518422),
cached as <data_dir>/frame.parquet on first load.
"""

import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, LabelEncoder, OneHotEncoder
from xgboost import XGBClassifier

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "anokas/sparse-xgboost-starter-2-26857"
COMPETITION = "talkingdata-mobile-user-demographics"
TASK = "multiclass"
TARGET = "group"
METRIC = "mlogloss"
MSS_COLUMNS = ("device_model", "n_events", "phone_brand")  # 20.10/4
SPLIT_SEED = kaggle.SPLIT_SEED
AUTHOR_FOLD_SEED = 4242

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))
TOKENS = r"\S+"


def _bags(folder: Path) -> pd.DataFrame:
    events = pd.read_csv(folder / "events.csv.zip", usecols=["event_id", "device_id"])
    apps = pd.read_csv(folder / "app_events.csv.zip", usecols=["event_id", "app_id"])
    labels = pd.read_csv(folder / "app_labels.csv.zip")
    device_apps = apps.merge(events, on="event_id")[["device_id", "app_id"]].drop_duplicates()
    device_labels = device_apps.merge(labels, on="app_id")[["device_id", "label_id"]].drop_duplicates()

    def joined(table: pd.DataFrame, column: str) -> pd.Series:
        return table.groupby("device_id")[column].agg(lambda s: " ".join(map(str, s)))

    return pd.DataFrame({"apps": joined(device_apps, "app_id"), "labels": joined(device_labels, "label_id")})


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    bags = _bags(Path(kaggle.frame_cli.DATA_DIR) / COMPETITION / "data")
    frame = frame.merge(bags, left_on="device_id", right_index=True, how="left")
    frame[["apps", "labels"]] = frame[["apps", "labels"]].fillna("")
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def _brand_model(X: pd.DataFrame) -> pd.DataFrame:
    return (X["phone_brand"].astype(str) + X["device_model"].astype(str)).to_frame("brand_model")


def build_pipeline() -> Pipeline:
    features = ColumnTransformer(
        [
            ("brand", OneHotEncoder(handle_unknown="ignore"), ["phone_brand"]),
            (
                "model",
                make_pipeline(
                    FunctionTransformer(_brand_model),
                    OneHotEncoder(handle_unknown="ignore"),
                ),
                ["phone_brand", "device_model"],
            ),
            ("apps", CountVectorizer(binary=True, token_pattern=TOKENS, lowercase=False), "apps"),
            ("labels", CountVectorizer(binary=True, token_pattern=TOKENS, lowercase=False), "labels"),
        ],
        sparse_threshold=1.0,
    )
    model = XGBClassifier(
        booster="gblinear",
        objective="multi:softprob",
        eval_metric="mlogloss",
        learning_rate=0.005,
        reg_lambda=3,
        reg_alpha=2,
        n_estimators=1000,
        early_stopping_rounds=25,
        random_state=0,
        n_jobs=N_JOBS,
    )
    return Pipeline([("features", features), ("model", model)])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    train = frame.loc[~test]
    classes = LabelEncoder().fit(frame[TARGET])
    y = classes.transform(train[TARGET])
    fit_rows, stop_rows = next(
        StratifiedKFold(10, shuffle=True, random_state=AUTHOR_FOLD_SEED).split(train, y)
    )
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    prepare, model = pipeline[:-1], pipeline.steps[-1][1]
    X_fit = prepare.fit_transform(train.iloc[fit_rows], y[fit_rows])
    X_stop = prepare.transform(train.iloc[stop_rows])
    model.fit(X_fit, y[fit_rows], eval_set=[(X_stop, y[stop_rows])], verbose=False)
    probabilities = model.predict_proba(prepare.transform(frame.loc[test]))
    y_test = classes.transform(frame.loc[test, TARGET])
    metric = log_loss(y_test, probabilities, labels=np.arange(len(classes.classes_)))
    return RunResult(float(metric), frame.index[test].to_numpy(), probabilities.argmax(axis=1))
