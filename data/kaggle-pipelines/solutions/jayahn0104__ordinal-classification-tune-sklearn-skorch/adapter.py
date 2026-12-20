"""CES adapter: Kaggle kernel jayahn0104/ordinal-classification-tune-sklearn-skorch (E70, 03.11.2026).

prudential-life-insurance-assessment: the risk class of a life insurance applicant. The
notebook's only submission (cell 78) re-expressed as a scikit-learn Pipeline; the
notebook is not executed. Cell numbers are those of the .ipynb; the author's seed
`config['random_state']` (2022, cell 5) is the run's model seed everywhere it appears.

  features — cells 13–37 over the training part and the holdout together, as the author
             concatenates train and test (unlabelled; no label reaches the model):
             columns with more than 30 % gaps dropped (cell 18); the four gap fills of
             cell 24 kept as written — each assigns the *grouping* column filled with the
             group median, so Employment_Info_1, _4 and _6 become copies of
             Employment_Info_3 and Medical_History_1 a copy of Medical_History_23;
             Medical_Keyword_* cast to uint8 (cell 31, no effect on the encoding);
             pd.get_dummies without drop_first (cell 33), MinMaxScaler fitted on all rows
             (cell 35), float32 (cell 37).
  outliers — IsolationForest(100 trees, random_state) on the training rows; rows whose
             decision_function is below q1 − 1.5·(q3 − q1) are dropped (cells 39–43).
  target   — Response − 1 (cell 45).
  model    — OrdinalClassifier of cell 51 (k − 1 binary models for y > k, class
             probabilities by differences) around three base models, each tuned by
             TuneSearchCV (Ray Tune, hyperopt, random_state; 5-fold unshuffled CV;
             accuracy and quadratic kappa, refit on kappa):
               linear — SGDClassifier(log loss, l2) over alpha × tol, 6 trials (cell 56);
               xgb    — XGBClassifier(binary:logistic) over n_estimators, learning_rate,
                        min_child_weight, gamma, subsample, colsample_bytree, max_depth,
                        4 trials (cell 60);
               mlp    — skorch NeuralNetClassifier around the author's torch MLP
                        (two LeakyReLU layers, dropout, BCEWithLogitsLoss, Adam,
                        EarlyStopping on valid_loss with lower_is_better=False, as
                        written) over lr, layer sizes, dropouts, batch size, weight
                        decay and the stopping threshold, 10 trials (cell 62).
             Their best parameters build the stack of cells 72 and 78: out-of-fold class
             probabilities of the three ordinal models over KFold(5, shuffle,
             random_state) feed a LogisticRegression(l2, max_iter 1000, random_state);
             the base models are refitted on all kept rows. Prediction: argmax + 1.

Not carried over: EDA, ANOVA and plots (cells 16, 20–23, 28, 30, 41–42 plots), the
random-forest search (cell 58; rf_ordinal is built in cell 78 but not in the stack),
the CV comparisons of the average and the stack (cells 68–70, 73–76), the CSV and the
submission file.

Seeding (01.11 (a)): the author never seeds torch, so the network's initial weights and
batch order differ between his runs; here torch is seeded with the model seed before
every network fit (`SeededNet`), as the E71 original is.

Behaviour on today's libraries (20.10/7), the same as the E71 check gives the original:
SGD loss 'log' is 'log_loss'; tune_sklearn 0.5.0 imports Ray's removed skopt searcher
(never used here, stubbed) and passes `fit_params` to cross_validate (now `params`);
Ray runs in local mode so the trials see these shims in-process; OpenMP is held to one
thread, since torch's and xgboost's two libomp copies crash a process together on macOS
(the adapter and the E71 original alike). With fewer trials than
hyperopt's 20 start-up points every configuration is a seeded random draw, so the
trials' order does not matter.

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
quadratic weighted kappa (the competition's), predictions are the classes.
"""

import os

# torch and xgboost each bring their own libomp; on macOS the second runtime's thread
# pool segfaults or deadlocks unless OpenMP stays single-threaded (set before both load).
os.environ["OMP_NUM_THREADS"] = "1"

import sys  # noqa: E402
import tempfile  # noqa: E402
import types  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd
import torch
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin, clone
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.metrics import accuracy_score, cohen_kappa_score, make_scorer
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler
from skorch import NeuralNetClassifier
from skorch.callbacks import EarlyStopping
from torch import nn
from xgboost import XGBClassifier

from ces_runner import kaggle
from ces_runner.adapter import RunResult

# tune_sklearn 0.5.0 imports a searcher Ray 2.40 no longer ships (only "bayesian" uses it).
sys.modules.setdefault("ray.tune.search.skopt", types.SimpleNamespace(SkOptSearch=None))
import ray  # noqa: E402
import tune_sklearn._trainable as _trainable  # noqa: E402
from tune_sklearn import TuneSearchCV  # noqa: E402

_cross_validate = _trainable.cross_validate


def _cross_validate_params(*args: Any, fit_params: Any = None, **kwargs: Any) -> Any:
    return _cross_validate(*args, params=fit_params, **kwargs)


_trainable.cross_validate = _cross_validate_params

NAME = "jayahn0104/ordinal-classification-tune-sklearn-skorch"
COMPETITION = "prudential-life-insurance-assessment"
TASK = "ordinal"
TARGET = "Response"
METRIC = "quadratic_kappa"
MSS_COLUMNS = ("BMI", "Wt", "Medical_History_15")  # 20.10/4
# The tuned base models are built inside fit; PPS moves the stack's fold count.
MODEL_PARAMS = ("n_folds",)
SPLIT_SEED = kaggle.SPLIT_SEED
AUTHOR_SEED = 2022

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))


def weighted_kappa(y_true: Any, y_pred: Any) -> float:
    try:
        score = cohen_kappa_score(y_true, y_pred, weights='quadratic')
    except Exception:
        score = np.nan
    return score


target_metric = make_scorer(weighted_kappa, greater_is_better=True)


class AuthorFeatures(BaseEstimator, TransformerMixin):
    """Cells 13–37 over every row it is given (training part first, holdout after)."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorFeatures":
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        all_features = X.copy()
        condition_col_idx = ((all_features.isnull().sum() / all_features.shape[0]) > 0.3).values
        all_features = all_features.iloc[:, ~condition_col_idx]
        method = 'median'
        all_features.loc[:, 'Employment_Info_1'] = all_features.loc[:, 'Employment_Info_3'].fillna(all_features.groupby('Employment_Info_3')['Employment_Info_1'].transform(method))
        all_features.loc[:, 'Employment_Info_4'] = all_features.loc[:, 'Employment_Info_3'].fillna(all_features.groupby('Employment_Info_5')['Employment_Info_4'].transform(method))
        all_features.loc[:, 'Employment_Info_6'] = all_features.loc[:, 'Employment_Info_3'].fillna(all_features.groupby('Employment_Info_3')['Employment_Info_6'].transform(method))
        all_features.loc[:, 'Medical_History_1'] = all_features.loc[:, 'Medical_History_23'].fillna(all_features.groupby('Medical_History_23')['Medical_History_1'].transform(method))
        assert not all_features.isnull().sum().any()
        var_idx = all_features.columns.str.startswith('Medical_Keyword')
        all_features.iloc[:, var_idx] = all_features.iloc[:, var_idx].astype(np.uint8)
        data_set = pd.get_dummies(all_features, drop_first=False)
        return MinMaxScaler().fit_transform(data_set).astype(np.float32)


class OrdinalClassifier(BaseEstimator):
    """Cell 51, as written (fit returns nothing; the skorch branch reshapes y)."""

    def __init__(self, clf: Any) -> None:
        self.clf = clf
        self.clfs: dict[int, Any] = {}

    def fit(self, X: Any, y: Any) -> None:
        self.unique_class = np.sort(np.unique(y))
        if self.unique_class.shape[0] > 2:
            for i in range(self.unique_class.shape[0] - 1):
                binary_y = (y > self.unique_class[i]).astype(np.uint8)
                clf = clone(self.clf)
                try:
                    clf.module
                except AttributeError:
                    clf.fit(X, binary_y)
                else:
                    binary_y_reshape = binary_y.astype('float32').reshape(-1, 1)
                    clf.fit(X, binary_y_reshape)
                self.clfs[i] = clf

    def predict_proba(self, X: Any) -> np.ndarray:
        clfs_predict = {k: self.clfs[k].predict_proba(X) for k in self.clfs}
        predicted = []
        for i, y in enumerate(self.unique_class):
            if i == 0:
                predicted.append(1 - clfs_predict[i][:, 1])
            elif i in clfs_predict:
                predicted.append(clfs_predict[i - 1][:, 1] - clfs_predict[i][:, 1])
            else:
                predicted.append(clfs_predict[i - 1][:, 1])
        try:
            self.clf.module
        except AttributeError:
            pred_proba = np.vstack(predicted).T
        else:
            pred_proba = np.hstack((predicted))
        return pred_proba

    def predict(self, X: Any) -> np.ndarray:
        return np.argmax(self.predict_proba(X), axis=1)

    def score(self, X: Any, y: Any, sample_weight: Any = None) -> float:
        _, indexed_y = np.unique(y, return_inverse=True)
        return accuracy_score(indexed_y, self.predict(X), sample_weight=sample_weight)


class MLP(nn.Module):
    def __init__(self, num_inputs: int = 0, num_outputs: int = 1, layer1: int = 512,
                 layer2: int = 256, dropout1: float = 0, dropout2: float = 0) -> None:
        super().__init__()
        self.linear_relu_stack = nn.Sequential(
            nn.Linear(num_inputs, layer1),
            nn.LeakyReLU(),
            nn.Dropout(dropout1),
            nn.Linear(layer1, layer2),
            nn.LeakyReLU(),
            nn.Dropout(dropout2),
            nn.Linear(layer2, num_outputs),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear_relu_stack(x)


class SeededNet(NeuralNetClassifier):
    """The author's skorch net; torch seeded before each fit (01.11 (a))."""

    def __init__(self, *args: Any, random_state: int = 0, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.random_state = random_state

    def fit(self, X: Any, y: Any = None, **fit_params: Any) -> "SeededNet":
        torch.manual_seed(self.random_state)
        return super().fit(X, y, **fit_params)


def _search(estimator: Any, parameters: dict[str, list[Any]], n_trials: int, seed: int,
            X: np.ndarray, y: np.ndarray, storage: str) -> dict[str, Any]:
    tune_search = TuneSearchCV(
        estimator, parameters, search_optimization='hyperopt', n_trials=n_trials, n_jobs=-1,
        scoring={'accuracy': 'accuracy', 'kappa': target_metric}, cv=5, refit='kappa',
        verbose=0, random_state=seed)
    tune_search.fit(X, y, tune_params={'storage_path': storage})
    return dict(tune_search.best_params_)


class TunedOrdinalStack(ClassifierMixin, BaseEstimator):
    """Cells 39–78: outlier filter, three tuned ordinal models, stacked by a logistic regression."""

    def __init__(self, n_folds: int = 5, random_state: int = AUTHOR_SEED) -> None:
        self.n_folds = n_folds
        self.random_state = random_state

    def _mlp(self, n_inputs: int) -> SeededNet:
        return SeededNet(
            MLP(num_inputs=n_inputs, num_outputs=1),
            module__num_inputs=n_inputs,
            criterion=nn.BCEWithLogitsLoss(),
            optimizer=torch.optim.Adam,
            device='cpu',
            verbose=0,
            callbacks=[EarlyStopping(monitor='valid_loss', patience=5,
                                     threshold=1e-3, lower_is_better=False)],
            random_state=self.random_state)

    def _tune(self, X: np.ndarray, y: np.ndarray, storage: str) -> list[Any]:
        seed = self.random_state
        linear = _search(OrdinalClassifier(SGDClassifier()), {
            'clf__alpha': list(np.geomspace(1e-5, 1e-2, 4)),
            'clf__max_iter': [1000],
            'clf__tol': [1e-4, 1e-3, 1e-2],
            'clf__loss': ['log_loss'],
            'clf__penalty': ['l2'],
            'clf__random_state': [seed],
        }, 6, seed, X, y, storage)
        xgb = _search(OrdinalClassifier(XGBClassifier(n_jobs=N_JOBS)), {
            'clf__n_estimators': [10, 50],
            'clf__learning_rate': list(np.geomspace(1e-2, 1, 3)),
            'clf__min_child_weight': [5, 10, 15],
            'clf__gamma': [0.5, 2],
            'clf__subsample': [0.6, 1.0],
            'clf__colsample_bytree': [0.6, 1.0],
            'clf__max_depth': [5, 10, 15],
            'clf__lambda': [1],
            'clf__objective': ['binary:logistic'],
            'clf__random_state': [seed],
        }, 4, seed, X, y, storage)
        mlp = self._mlp(X.shape[1])
        mlp_params = _search(OrdinalClassifier(mlp), {
            'clf__lr': list(np.geomspace(1e-4, 1e-1, 4)),
            'clf__module__layer1': [128, 256, 512],
            'clf__module__layer2': [128, 256, 512],
            'clf__module__dropout1': [0, 0.1],
            'clf__module__dropout2': [0, 0.1],
            'clf__batch_size': [128, 256],
            'clf__optimizer__weight_decay': list(np.geomspace(1e-5, 1e-1, 5)),
            'clf__max_epochs': [2000],
            'clf__iterator_train__shuffle': [True],
            'clf__callbacks__EarlyStopping__threshold': [1e-4, 1e-3],
        }, 10, seed, X, y, storage)
        self.best_params_ = {'linear': linear, 'xgb': xgb, 'mlp': mlp_params}
        return [
            OrdinalClassifier(SGDClassifier()).set_params(**linear),
            OrdinalClassifier(XGBClassifier(n_jobs=N_JOBS)).set_params(**xgb),
            OrdinalClassifier(mlp).set_params(**mlp_params),
        ]

    def fit(self, X: np.ndarray, y: Any) -> "TunedOrdinalStack":
        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y)
        forest = IsolationForest(n_estimators=100, max_samples='auto', n_jobs=N_JOBS,
                                 random_state=self.random_state)
        forest.fit(X)
        normality = forest.decision_function(X)
        q1, q3 = np.quantile(normality, 0.25), np.quantile(normality, 0.75)
        keep = normality >= q1 - 1.5 * (q3 - q1)
        X, y = X[keep], y[keep]
        y_trans = (y - 1).astype(np.int64)
        self.classes_ = np.unique(y)
        if not ray.is_initialized():
            os.environ.setdefault("RAY_USAGE_STATS_ENABLED", "0")
            ray.init(local_mode=True, num_cpus=1, include_dashboard=False,
                     log_to_driver=False, configure_logging=False)
        with tempfile.TemporaryDirectory(prefix="ces-ray-") as storage:
            self.estimators_ = self._tune(X, y_trans, storage)
        kf = KFold(n_splits=self.n_folds, random_state=self.random_state, shuffle=True)
        preds, y_valid_list = [], []
        for train_idx, valid_idx in kf.split(X):
            valid_preds = []
            for estimator in self.estimators_:
                estimator.fit(X[train_idx], y_trans[train_idx])
                valid_preds.append(estimator.predict_proba(X[valid_idx]))
            preds.append(np.hstack(valid_preds))
            y_valid_list.append(y_trans[valid_idx])
        for estimator in self.estimators_:
            estimator.fit(X, y_trans)
        self.final_ = LogisticRegression(penalty='l2', max_iter=1000, random_state=self.random_state)
        self.final_.fit(np.vstack(preds), np.hstack(y_valid_list))
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float32)
        test_preds = np.hstack([e.predict_proba(X) for e in self.estimators_])
        return self.final_.predict_proba(test_preds)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.predict_proba(X).argmax(axis=1) + 1


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    return Pipeline([("features", AuthorFeatures()), ("model", TunedOrdinalStack())])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    train, held = frame.loc[~test], frame.loc[test]
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    prepare, model = pipeline[:-1], pipeline.steps[-1][1]
    features = prepare.fit_transform(pd.concat([train, held]).drop(columns=["Id", TARGET]))
    model.fit(features[:len(train)], train[TARGET].to_numpy())
    predicted = model.predict(features[len(train):])
    metric = cohen_kappa_score(held[TARGET], predicted, weights="quadratic")
    return RunResult(float(metric), held.index.to_numpy(), predicted)
