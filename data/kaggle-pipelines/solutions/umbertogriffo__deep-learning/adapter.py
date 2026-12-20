"""CES adapter: Kaggle kernel umbertogriffo/deep-learning (E70, 06.11.2026).

mercedes-benz-greener-manufacturing: the time a car spends on the test bench. The
script's Keras network, fitted through the scikit-learn wrapper KerasRegressor (05.11 aa),
re-expressed as a scikit-learn Pipeline; the script itself is not executed. Line numbers
are those of original/deep-learning.py.

  dummies — one-hot of the text columns X0–X8 (pd.get_dummies, drop_first False) over the
            training and test rows together, appended after the other columns, ID and the
            target left out (l. 51–81); like the author's concatenation it is fitted on every
            row at once, training part first.
  model   — the network of l. 114–144, input_dims the number of features (l. 151):
            Dense(input_dims)–BatchNorm–relu–Dropout 0.4, Dense(input_dims)–BatchNorm–tanh–
            Dropout 0.4, Dense(input_dims//2)–BatchNorm–tanh–Dropout 0.4,
            Dense(input_dims//4, tanh), Dense(1, linear); MSE loss, adam, the author's R²
            metric (l. 101–104). KerasRegressor with batch_size 30 (l. 155–160), fitted for up
            to 500 epochs with shuffling on 80 % of the rows (train_test_split random_state 42,
            l. 259–264) and the other 20 % as validation, with EarlyStopping on val_r2_keras
            (patience 20, max) and ModelCheckpoint of the best val_r2_keras (l. 244–256,
            267–275); the checkpoint, when written, is loaded back and predicts (l. 302–304,
            329). That is the last submission the script writes (keras-baseline.csv,
            l. 333–334), so it is the one carried over (21.10/1).

Not carried over: the 4-fold cross-validation (l. 170–241), which prints scores and writes
per-fold submissions that are not the last one; the plots (l. 9, 11, 280–300, 306–317); the
train/validation scores printed after the fit (l. 320–325); the input listing (l. 17).

The author seeds numpy (l. 38), which in Keras 3 seeds neither the weights, dropout nor
the shuffling; keras.utils.set_random_seed takes the run's model seed right before the fit
(01.11 a) and TensorFlow runs with op determinism, as in the E71 original. The split seed
42 is the author's and stays fixed. Changes of today's libraries, the same as the E71 check
gives the original (20.10/7): KerasRegressor comes from scikeras (keras.wrappers.scikit_learn
is gone) without nb_epoch, which scikeras hands to the build function (Keras 2 ignored it, unverified);
scikeras drops callbacks given to fit, so they are set on the estimator; the metric uses
keras.ops; dummies are uint8 as in the author's pandas (bool dummies make .values an object
array that Keras refuses). Under Keras 3 and scikeras the metric gets y_true of shape (batch,)
and y_pred of shape (batch, 1), so y_true - y_pred broadcasts and val_r2_keras is not an R²;
it still decides early stopping and the checkpoint, here as in the original (05.11 s).

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric R²
(the competition's), predictions are times.
"""

import os
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import keras  # noqa: E402
import tensorflow as tf  # noqa: E402
from keras import ops  # noqa: E402
from keras.callbacks import EarlyStopping, ModelCheckpoint  # noqa: E402
from keras.layers import Activation, BatchNormalization, Dense, Dropout  # noqa: E402
from keras.models import Sequential, load_model  # noqa: E402
from scikeras.wrappers import KerasRegressor  # noqa: E402
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin  # noqa: E402
from sklearn.metrics import r2_score  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402

from ces_runner import kaggle  # noqa: E402
from ces_runner.adapter import RunResult  # noqa: E402

NAME = "umbertogriffo/deep-learning"
COMPETITION = "mercedes-benz-greener-manufacturing"
TASK = "regression"
TARGET = "y"
METRIC = "r2"
MSS_COLUMNS = ("X0", "X127", "X314")  # 20.10/4
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))
tf.config.threading.set_intra_op_parallelism_threads(N_JOBS)
tf.config.threading.set_inter_op_parallelism_threads(1)
tf.config.experimental.enable_op_determinism()


class AuthorDummies(BaseEstimator, TransformerMixin):
    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorDummies":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        cf = X.select_dtypes(include=['object']).columns
        # uint8 as the author's pandas made them; bool dummies make .values an object array.
        dummies = pd.get_dummies(X[cf], drop_first=False, dtype=np.uint8)
        return pd.concat([X.drop(cf, axis=1), dummies], axis=1).drop(['ID'], axis=1)


def r2_keras(y_true: Any, y_pred: Any) -> Any:
    SS_res = ops.sum(ops.square(y_true - y_pred))
    SS_tot = ops.sum(ops.square(y_true - ops.mean(y_true)))
    return 1 - SS_res / (SS_tot + keras.backend.epsilon())


def _builder(input_dims: int, act_func: str) -> Any:
    def model() -> Sequential:
        model = Sequential()
        model.add(Dense(input_dims, input_dim=input_dims))
        model.add(BatchNormalization())
        model.add(Activation('relu'))
        model.add(Dropout(0.4))
        model.add(Dense(input_dims))
        model.add(BatchNormalization())
        model.add(Activation(act_func))
        model.add(Dropout(0.4))
        model.add(Dense(input_dims // 2))
        model.add(BatchNormalization())
        model.add(Activation(act_func))
        model.add(Dropout(0.4))
        model.add(Dense(input_dims // 4, activation=act_func))
        model.add(Dense(1, activation='linear'))
        model.compile(loss='mean_squared_error', optimizer='adam', metrics=[r2_keras])
        return model
    return model


class AuthorNet(RegressorMixin, BaseEstimator):
    """l. 146–160 and 243–304: the final fit with early stopping and the best checkpoint."""

    def __init__(self, act_func: str = 'tanh', batch_size: int = 30, epochs: int = 500,
                 patience: int = 20, random_state: int = 0) -> None:
        self.act_func = act_func
        self.batch_size = batch_size
        self.epochs = epochs
        self.patience = patience
        self.random_state = random_state

    def fit(self, X: Any, y: Any) -> "AuthorNet":
        X, y = np.asarray(X), np.asarray(y)
        estimator = KerasRegressor(build_fn=_builder(X.shape[1], self.act_func),
                                   batch_size=self.batch_size, verbose=0)
        X_tr, X_val, y_tr, y_val = train_test_split(X, y, test_size=0.2, random_state=42)
        keras.utils.set_random_seed(self.random_state)
        with tempfile.TemporaryDirectory(prefix="ces-umbertogriffo-") as tmp:
            model_path = os.path.join(tmp, 'keras_model.h5')
            callbacks = [
                EarlyStopping(monitor='val_r2_keras', patience=self.patience, mode='max', verbose=0),
                ModelCheckpoint(model_path, monitor='val_r2_keras', save_best_only=True,
                                mode='max', verbose=0),
            ]
            # scikeras drops callbacks passed to fit (wrappers.py, _fit_keras_model).
            estimator.set_params(callbacks=callbacks)
            estimator.fit(X_tr, y_tr, epochs=self.epochs, validation_data=(X_val, y_val),
                          verbose=0, shuffle=True)
            self.model_ = estimator
            if os.path.isfile(model_path):
                self.model_ = load_model(model_path, custom_objects={'r2_keras': r2_keras})
        return self

    def predict(self, X: Any) -> np.ndarray:
        return np.asarray(self.model_.predict(np.asarray(X), verbose=0)).ravel()


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    return Pipeline([("dummies", AuthorDummies()), ("model", AuthorNet())])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    train, held = frame.loc[~test], frame.loc[test]
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    prepare, model = pipeline[:-1], pipeline.steps[-1][1]
    features = prepare.fit_transform(pd.concat([train, held]).drop(columns=[TARGET]))
    model.fit(features.iloc[:len(train)].values, train[TARGET].to_numpy())
    predicted = model.predict(features.iloc[len(train):].values)
    return RunResult(float(r2_score(held[TARGET], predicted)), held.index.to_numpy(), predicted)
