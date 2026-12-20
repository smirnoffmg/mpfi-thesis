"""CES adapter: Kaggle kernel opanichev/lgb-as-always (E70, transfer of 03.11.2026).

costa-rican-household-poverty-prediction: the poverty level of a household, scored on
heads of household. The author's script re-expressed as a scikit-learn Pipeline; the
script is not executed. Line numbers are those of lgb-as-always.py.

  features — the author's feature code over train and test together (lines 28–96):
             `dependency` turned into floats, its strings ("no", "yes") into columns
             dependency_no and dependency_yes (lines 33–50); text columns idhogar,
             edjefe, edjefa label-encoded on all rows at once (lines 63–73); fifteen
             ratio features (lines 76–95); Id dropped (line 113). Like the author's
             train/test concatenation, it is applied to every row at once: the
             training part first, the holdout after.
  model    — 25 LightGBM models of a 5 × 5 RepeatedKFold over all people of the
             training part (random_state 0, lines 99–162), each fold: both its parts
             undersampled to the rarest class by RandomUnderSampler (random_state 0,
             lines 166–172); ce.TargetEncoder on idhogar, rooms, bedrooms, r4t3,
             hogar_adul, dependency, ce.HashingEncoder with 4 components on all
             initial columns and another on the six, each fitted on the fold's training
             rows and appended with suffixes _te, _he0, _he1 (lines 151–246); LightGBM
             multiclass (gbdt, 31 leaves, depth 32, lr 0.05, feature and bagging fraction
             0.85 every 5 iterations, lambda_l2 1, lines 134–149) stopping after 100
             rounds without gain in multi_logloss on the fold's undersampled validation
             part (lines 252–273). Test probabilities at the best iteration are summed in
             float16 over the 25 folds and divided by their count, the class is the
             argmax (lines 289–326).

The model seed moves the fold split, the undersampler and LightGBM's bagging and
feature seeds (bagging_seed 3 + seed, feature_fraction_seed 2 + seed: at seed 0 these
are LightGBM's defaults, which the author leaves alone). LightGBM runs on CES_N_JOBS
threads instead of the author's 6. The hashing encoders hash in one process
(max_process 1) instead of a fork pool of half the cores: the hash of a row does not
depend on the process that computes it.

Behaviour of the author's pandas kept on today's libraries (20.10/7), the same as the
E71 check gives the original: strings are object columns, as pandas read them in 2018;
the loop of lines 37–43 writes the floats into `dependency` itself (`.values` was a view
of the frame), so the dummies of lines 46–47 compare floats with "no" and "yes" and are
all zero; imblearn's `fit_sample` is `fit_resample`; early stopping and logging are
LightGBM 4 callbacks.

Not carried over: the per-fold F1 print, the feature importance print (lines 275–287),
the submission files (lines 316–328).

Evaluation: the competition's holdout is a fifth of the households, whole (20.10/9);
the model is fitted on every person of the training part, as the author fits on every
row of train; macro F1 and predictions on the holdout's heads of household, as the
competition scores them.
"""

import os
from pathlib import Path
from typing import Any

import category_encoders as ce
import lightgbm as lgb
import numpy as np
import pandas as pd
from imblearn.under_sampling import RandomUnderSampler
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.metrics import f1_score
from sklearn.model_selection import RepeatedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "opanichev/lgb-as-always"
COMPETITION = "costa-rican-household-poverty-prediction"
TASK = "ordinal"
TARGET = "Target"
GROUP = "idhogar"
METRIC = "macro_f1"
MSS_COLUMNS = ("meaneduc", "SQBmeaned", "SQBdependency")  # 20.10/4, group key excluded
# The boosters are built inside the fold loop, out of mpfi's reach.
MODEL_PARAMS = ("n_splits", "n_repeats")
SPLIT_SEED = kaggle.SPLIT_SEED
ID = "Id"

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))

LGB_PARAMS = {
    'boosting_type': 'gbdt',
    'objective': 'multiclass',
    'metric': 'multi_logloss',
    'max_depth': 32,
    'num_leaves': 31,
    'learning_rate': 0.05,
    'feature_fraction': 0.85,
    'bagging_fraction': 0.85,
    'bagging_freq': 5,
    'verbose': -1,
    'lambda_l2': 1.0,
    'min_gain_to_split': 0,
}
ENC_COLS = ['idhogar', 'rooms', 'bedrooms', 'r4t3', 'hogar_adul', 'dependency']


def _extract_features(df: pd.DataFrame) -> None:
    df['bedrooms_to_rooms'] = df['bedrooms']/df['rooms']
    df['rent_to_rooms'] = df['v2a1']/df['rooms']
    df['rent_to_bedrooms'] = df['v2a1']/df['bedrooms']
    df['tamhog_to_rooms'] = df['tamhog']/df['rooms']
    df['tamhog_to_bedrooms'] = df['tamhog']/df['bedrooms']
    df['r4t3_to_tamhog'] = df['r4t3']/df['tamhog']
    df['r4t3_to_rooms'] = df['r4t3']/df['rooms']
    df['r4t3_to_bedrooms'] = df['r4t3']/df['bedrooms']
    df['rent_to_r4t3'] = df['v2a1']/df['r4t3']
    df['v2a1_to_r4t3'] = df['v2a1']/(df['r4t3'] - df['r4t1'])
    df['hhsize_to_rooms'] = df['hhsize']/df['rooms']
    df['hhsize_to_bedrooms'] = df['hhsize']/df['bedrooms']
    df['rent_to_hhsize'] = df['v2a1']/df['hhsize']
    df['qmobilephone_to_r4t3'] = df['qmobilephone']/df['r4t3']
    df['qmobilephone_to_v18q1'] = df['qmobilephone']/df['v18q1']


class AuthorFeatures(BaseEstimator, TransformerMixin):
    """Lines 28–96 and 113 over every row at once, as the author's df_all."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorFeatures":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.astype({c: object for c in X.columns if pd.api.types.is_string_dtype(X[c])})
        c = 'dependency'
        x = df[c].to_numpy(dtype=object, copy=True)
        strs = []
        for i, v in enumerate(x):
            try:
                val = float(v)
            except (TypeError, ValueError):
                strs.append(v)
                val = np.nan
            x[i] = val
        # The author's x was a view of the column: the dummies see the floats already.
        for s in np.unique(strs):
            df[c + '_' + s] = [1 if v == s else 0 for v in x]
        df[c] = x
        df[c] = df[c].astype(float)
        cols = [f_ for f_ in df.columns if df[f_].dtype == 'object' and f_ != ID]
        for col in cols:
            df[col] = LabelEncoder().fit_transform(df[col].astype(str))
        _extract_features(df)
        return df.drop(columns=[ID], errors='ignore')


def _encode(encoder: Any, X_train: pd.DataFrame, others: list[pd.DataFrame], y_train: Any,
            suffix: str) -> list[pd.DataFrame]:
    encoder.fit(X_train, y_train)
    out = [encoder.transform(X.copy()) for X in [X_train, *others]]
    for enc in out:
        enc.columns = [c + '_' + suffix for c in enc.columns]
    return out


class FoldEnsemble(ClassifierMixin, BaseEstimator):
    """Lines 98–314: the fold loop, its encoders and LightGBM models, float16 average."""

    def __init__(self, n_splits: int = 5, n_repeats: int = 5, random_state: int = 0) -> None:
        self.n_splits = n_splits
        self.n_repeats = n_repeats
        self.random_state = random_state

    def _with_encoders(self, encoders: list[Any], X: pd.DataFrame, initial: list[str]) -> pd.DataFrame:
        te, he0, he1 = encoders
        X = pd.concat([X, _with_suffix(te.transform(X[ENC_COLS].copy()), 'te')], axis=1)
        X = pd.concat([X, _with_suffix(he0.transform(X[initial].copy()), 'he0')], axis=1)
        return pd.concat([X, _with_suffix(he1.transform(X[ENC_COLS].copy()), 'he1')], axis=1)

    def fit(self, X: pd.DataFrame, y: Any) -> "FoldEnsemble":
        X = X.reset_index(drop=True)
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        c2i = {c: i for i, c in enumerate(self.classes_)}
        y_le = np.array([c2i[c] for c in y])
        self.feature_names_initial_ = list(X.columns)
        params = {**LGB_PARAMS, 'num_class': len(self.classes_), 'num_threads': N_JOBS,
                  'bagging_seed': 3 + self.random_state,
                  'feature_fraction_seed': 2 + self.random_state}
        kf = RepeatedKFold(n_splits=self.n_splits, n_repeats=self.n_repeats,
                           random_state=self.random_state)
        self.folds_ = []
        for train_index, valid_index in kf.split(X, y):
            sampler = RandomUnderSampler(random_state=self.random_state)
            X_train_index, y_train = sampler.fit_resample(train_index.reshape(-1, 1), y_le[train_index])
            X_valid_index, y_valid = sampler.fit_resample(valid_index.reshape(-1, 1), y_le[valid_index])
            X_train = X.loc[X_train_index.ravel()].copy()
            X_valid = X.loc[X_valid_index.ravel()].copy()

            te = ce.TargetEncoder(cols=ENC_COLS)
            enc_train, enc_valid = _encode(te, X_train[ENC_COLS], [X_valid[ENC_COLS]], y_train, 'te')
            X_train = pd.concat([X_train, enc_train], axis=1)
            X_valid = pd.concat([X_valid, enc_valid], axis=1)
            initial = self.feature_names_initial_
            he0 = ce.HashingEncoder(cols=initial, n_components=4, max_process=1)
            enc_train, enc_valid = _encode(he0, X_train[initial], [X_valid[initial]], y_train, 'he0')
            X_train = pd.concat([X_train, enc_train], axis=1)
            X_valid = pd.concat([X_valid, enc_valid], axis=1)
            he1 = ce.HashingEncoder(cols=ENC_COLS, n_components=4, max_process=1)
            enc_train, enc_valid = _encode(he1, X_train[ENC_COLS], [X_valid[ENC_COLS]], y_train, 'he1')
            X_train = pd.concat([X_train, enc_train], axis=1)
            X_valid = pd.concat([X_valid, enc_valid], axis=1)

            feature_names = list(X_train.columns)
            lgb_train = lgb.Dataset(X_train.values, y_train, feature_name=feature_names)
            lgb_valid = lgb.Dataset(X_valid.values, y_valid, feature_name=feature_names)
            model = lgb.train(
                params,
                lgb_train,
                num_boost_round=99999,
                valid_sets=[lgb_train, lgb_valid],
                callbacks=[lgb.early_stopping(100, verbose=False)],
            )
            self.folds_.append(([te, he0, he1], model))
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        p_buf: Any = []
        for encoders, model in self.folds_:
            X_test = self._with_encoders(encoders, X.copy(), self.feature_names_initial_).values
            p = model.predict(X_test, num_iteration=model.best_iteration)
            if len(p_buf) == 0:
                p_buf = np.array(p, dtype=np.float16)
            else:
                p_buf += np.array(p, dtype=np.float16)
        return p_buf / len(self.folds_)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


def _with_suffix(enc: pd.DataFrame, suffix: str) -> pd.DataFrame:
    enc.columns = [c + '_' + suffix for c in enc.columns]
    return enc


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    return Pipeline([("features", AuthorFeatures()), ("model", FoldEnsemble())])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed, group=GROUP)
    train, held = frame.loc[~test], frame.loc[test]
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    prepare, model = pipeline[:-1], pipeline.steps[-1][1]
    rows = pd.concat([train, held]).drop(columns=[TARGET]).reset_index(drop=True)
    features = prepare.fit_transform(rows)
    fit_rows, held_rows = features.iloc[:len(train)], features.iloc[len(train):]
    model.fit(fit_rows, train[TARGET].to_numpy())
    heads_held = (held['parentesco1'] == 1).to_numpy()
    predicted = model.predict(held_rows[heads_held])
    metric = f1_score(held[TARGET].to_numpy()[heads_held], predicted, average='macro')
    return RunResult(float(metric), held.index[heads_held].to_numpy(), predicted)
