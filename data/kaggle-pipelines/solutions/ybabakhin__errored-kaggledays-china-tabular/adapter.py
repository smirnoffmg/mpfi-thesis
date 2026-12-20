"""CES adapter: Kaggle kernel ybabakhin/errored-kaggledays-china-tabular (E70, 04.11.2026).

costa-rican-household-poverty-prediction: the poverty level of a household, scored on
heads of household. The notebook's LightGBM model re-expressed as a scikit-learn
Pipeline; the notebook is not executed. Cell numbers are those of
errored-kaggledays-china-tabular.ipynb.

  features — cells 6 and 8 over the training part and the holdout together, as the author
             concatenates train and test: the columns area2, tamhog, hhsize, agesq and SQB*
             dropped; thirteen one-hot groups (pared, piso, techo, abastagua, sanitario,
             energcocinar, elimbasu, epared, etecho, eviv, lugar, tipovivi and the four
             electricity columns) turned into one text column each holding the name of the
             set column, "NEW_CAT" where none is set; gaps filled with -999; ratio features
             (taken by the author from the kernel gaxxxx/exploratory-data-analysis-lightgbm,
             cell 8 comment) and means, std, min, max, sum over each household (idhogar).
             Nothing here is fitted to statistics of the rows: households are whole in
             either part (20.10/9), so the household aggregates never cross the parts.
  model    — cells 2, 15, 16, 18, 22: heads of household only (cell 15); the label encoded
             1–4 → 0–3; Id, idhogar, parentesco1 dropped; five stratified folds
             (shuffle, random_state 1, fixed by the author); in each fold every text column
             target-encoded by the author's TargetEncoder (out-of-fold over a KFold with
             random_state 1, smoothing alpha 5, on the training fold's labels) and an
             LGBMClassifier (multiclass, lr 0.1, up to 1000 trees, balanced class
             weights, colsample_bytree 0.9, subsample 0.8 every iteration, lambda_l2 1)
             stopped after 200 rounds without gain in multi_logloss on the validation
             fold; the class probabilities of the five folds averaged, argmax, decoded.

Kept as written, an author bug: TargetEncoder.fit_transform keeps a reference to the
training fold, and cell 18 then writes the encoded column into that same frame, so
transform() groups by the encoded floats while the validation and test columns still hold
the text categories: every category of a validation or test row maps to nothing and is
filled with the training fold's global mean of the label. The model learns from the
out-of-fold encodings and predicts with these columns constant. The encoder objects are
kept per fold, so predict reproduces it.

Seeds: LightGBM's default seeds (the author passes none) replaced by the run seed; the
fold seeds 1 stay fixed. The notebook's global seed 13 (cell 0) reaches no step.

Behaviour on today's libraries (20.10/7), the same as the E71 check gives the original:
text columns are treated as the author's object columns (pandas 3 reads them as str);
early stopping is a LightGBM 4 callback.

Not carried over: train.head() and value counts (cells 11, 13, 23–25), feature importance
and its plot (cells 19, 20), the submission file (cell 22 writes it), printed fold scores.

Evaluation: the competition's holdout is a fifth of the households, whole (20.10/9);
macro F1 and predictions on its heads of household, as the competition scores them.
"""

import os
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.metrics import f1_score
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "ybabakhin/errored-kaggledays-china-tabular"
COMPETITION = "costa-rican-household-poverty-prediction"
TASK = "ordinal"
TARGET = "Target"
GROUP = "idhogar"
METRIC = "macro_f1"
MSS_COLUMNS = ("meaneduc", "SQBmeaned", "SQBdependency")  # 20.10/4, group key excluded
# The LightGBM settings live inside the fold loop; mpfi moves them by name (PPS).
MODEL_PARAMS = ("params",)
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))

OHE_GROUPS = ["pared", "piso", "techo", "abastagua", "sanitario", "energcocinar", "elimbasu",
              "epared", "etecho", "eviv", "lugar", "tipovivi", "electricity"]
ID_COLUMNS = ["Id", "idhogar", "parentesco1"]
PARAMS = {
    "learning_rate": 0.1,
    "objective": "multiclass",
    "metric": "multi_logloss",
    "n_estimators": 1000,
    "class_weight": "balanced",
    "colsample_bytree": 0.9,
    "subsample": 0.8,
    "subsample_freq": 1,
    "num_class": 4,
    "lambda_l2": 1,
}


def _is_text(column: pd.Series) -> bool:
    return column.dtype == "object" or pd.api.types.is_string_dtype(column)


def _preprocess(data: pd.DataFrame, raw_columns: list[str]) -> pd.DataFrame:
    features_to_drop = ["area2", "tamhog", "hhsize", "agesq"]
    features_to_drop += [x for x in data.columns if "SQB" in x]
    data = data.drop(features_to_drop, axis=1)
    for ohe in OHE_GROUPS:
        if ohe != "electricity":
            ohe_cols = [x for x in raw_columns if x.startswith(ohe)]
        else:
            ohe_cols = ["public", "planpri", "noelec", "coopele"]
        data[ohe] = np.where(
            data[ohe_cols].sum(axis=1) == 0, "NEW_CAT", data[ohe_cols].idxmax(axis=1)
        ).astype(object)
        data = data.drop(ohe_cols, axis=1)
    return data.fillna(-999)


def _generate(data: pd.DataFrame) -> pd.DataFrame:
    data = data.copy()
    data["adult"] = data["hogar_adul"] - data["hogar_mayor"]
    data["dependency_count"] = data["hogar_nin"] + data["hogar_mayor"]
    data["dependency"] = np.where(data["adult"] == 0, 1, data["dependency_count"] / data["adult"])
    data["child_percent"] = data["hogar_nin"] / data["hogar_total"]
    data["elder_percent"] = data["hogar_mayor"] / data["hogar_total"]
    data["adult_percent"] = data["hogar_adul"] / data["hogar_total"]
    data["rent_per_bedroom"] = data["v2a1"] / data["bedrooms"]
    data["male_per_bedroom"] = data["r4h3"] / data["bedrooms"]
    data["female_per_bedroom"] = data["r4m3"] / data["bedrooms"]
    data["bedrooms_per_person_household"] = data["hogar_total"] / data["bedrooms"]
    data["escolari_age"] = data["escolari"] / data["age"]
    aggr_mean_list = ["rez_esc", "dis", "male", "female"]
    aggr_mean_list += [f"estadocivil{x}" for x in range(1, 8)]
    aggr_mean_list += [f"parentesco{x}" for x in range(2, 13)]
    aggr_mean_list += [f"instlevel{x}" for x in range(1, 10)]
    for item in aggr_mean_list:
        data[item + "_mean"] = data.groupby("idhogar")[item].transform("mean")
    for item in ["escolari", "age", "escolari_age"]:
        for function in ["mean", "std", "min", "max", "sum"]:
            data[item + "_" + function] = data.groupby("idhogar")[item].transform(function).fillna(0)
    return data


class AuthorFeatures(BaseEstimator, TransformerMixin):
    """Cells 6 and 8 over the parts concatenated, as the author does with train and test."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorFeatures":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.astype({c: object for c in X.columns if pd.api.types.is_string_dtype(X[c])})
        return _generate(_preprocess(X, list(X.columns)))


class TargetEncoder:
    """Cell 2, as written (the reference to the training frame included)."""

    def __init__(self, target: str, alpha: int = 5) -> None:
        self.target = target
        self.alpha = alpha

    def fit_transform(self, train: pd.DataFrame, categorical: str) -> np.ndarray:
        self.train = train
        self.categorical = categorical
        kf = KFold(n_splits=5, random_state=1, shuffle=True)
        train_feature = np.zeros(len(train))
        for train_index, test_index in kf.split(train):
            cv_train, cv_test = train.iloc[train_index], train.iloc[test_index]
            train_feature[test_index] = self._test_mean_target_encoding(cv_train, cv_test)
        return train_feature

    def transform(self, test: pd.DataFrame) -> np.ndarray:
        return self._test_mean_target_encoding(self.train, test)

    def _test_mean_target_encoding(self, train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
        global_mean = train[self.target].mean()
        train_groups = train.groupby(self.categorical)
        category_sum = train_groups[self.target].sum()
        category_size = train_groups.size()
        train_statistics = (category_sum + global_mean * self.alpha) / (category_size + self.alpha)
        return test[self.categorical].map(train_statistics).fillna(global_mean).values


class FoldEncodedLightGBM(ClassifierMixin, BaseEstimator):
    """Cells 15–18: target encoding and an early-stopped LightGBM in each of five folds."""

    def __init__(self, params: dict[str, Any] | None = None, n_folds: int = 5,
                 fold_seed: int = 1, alpha: int = 5, stopping_rounds: int = 200,
                 random_state: int = 0) -> None:
        self.params = params
        self.n_folds = n_folds
        self.fold_seed = fold_seed
        self.alpha = alpha
        self.stopping_rounds = stopping_rounds
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y: Any) -> "FoldEncodedLightGBM":
        self.label_encoder_ = LabelEncoder()
        y_codes = self.label_encoder_.fit_transform(np.asarray(y))
        self.classes_ = self.label_encoder_.classes_
        data = X.drop(ID_COLUMNS, axis=1).assign(**{TARGET: np.asarray(y)})
        skf = StratifiedKFold(n_splits=self.n_folds, shuffle=True, random_state=self.fold_seed)
        self.folds_ = []
        for train_index, valid_index in skf.split(data, y_codes):
            X_train = data.iloc[train_index].copy()
            X_valid = data.iloc[valid_index].copy()
            encoders = {}
            for f in X_train.columns:
                if _is_text(X_train[f]) and f not in ["Id", "idhogar", TARGET]:
                    te = TargetEncoder(target=TARGET, alpha=self.alpha)
                    X_train[f] = te.fit_transform(X_train, f)
                    X_valid[f] = te.transform(X_valid)
                    encoders[f] = te
            X_train = X_train.drop([TARGET], axis=1)
            X_valid = X_valid.drop([TARGET], axis=1)
            clf = lgb.LGBMClassifier(**(self.params or {}), n_jobs=N_JOBS,
                                     random_state=self.random_state, verbosity=-1)
            clf.fit(X_train, y_codes[train_index], eval_set=[(X_valid, y_codes[valid_index])],
                    callbacks=[lgb.early_stopping(self.stopping_rounds, verbose=False)])
            self.folds_.append((encoders, clf))
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        X_test = X.drop(ID_COLUMNS, axis=1).copy()
        y_preds = np.zeros((len(X_test), len(self.classes_)))
        for encoders, clf in self.folds_:
            for f, te in encoders.items():
                X_test[f] = te.transform(X_test)
            y_preds += clf.predict_proba(X_test) / self.n_folds
        return y_preds

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.label_encoder_.inverse_transform(np.argmax(self.predict_proba(X), axis=1))


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    return Pipeline([("features", AuthorFeatures()),
                     ("model", FoldEncodedLightGBM(dict(PARAMS)))])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed, group=GROUP)
    train, held = frame.loc[~test], frame.loc[test]
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    prepare, model = pipeline[:-1], pipeline.steps[-1][1]
    features = prepare.fit_transform(pd.concat([train, held]).drop(columns=[TARGET]))
    fit_rows, held_rows = features.iloc[:len(train)], features.iloc[len(train):]
    heads_fit = (fit_rows["parentesco1"] == 1).to_numpy()
    heads_held = (held_rows["parentesco1"] == 1).to_numpy()
    model.fit(fit_rows[heads_fit], train[TARGET].to_numpy()[heads_fit])
    predicted = model.predict(held_rows[heads_held])
    metric = f1_score(held[TARGET].to_numpy()[heads_held], predicted, average="macro")
    return RunResult(float(metric), held.index[heads_held].to_numpy(), predicted)
