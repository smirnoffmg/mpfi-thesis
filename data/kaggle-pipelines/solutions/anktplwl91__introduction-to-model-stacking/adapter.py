"""CES adapter: Kaggle kernel anktplwl91/introduction-to-model-stacking (E70, 02.11.2026).

costa-rican-household-poverty-prediction: the poverty level of a household, scored on
heads of household. The notebook's stacked model re-expressed as a scikit-learn
Pipeline; the notebook is not executed. Cell numbers are those of
introduction-to-model-stacking.ipynb.

  features — the author's preprocessing, kept as written (cells 9–25), over train and
             test rows together as the author's concatenation does (cell 7): the training
             part first, the holdout after. rez_esc, v18q1 and v2a1 dropped, SQBmeaned and
             meaneduc filled with their median (cell 9); meaneduc, overcrowding,
             SQBovercrowding, SQBdependency and SQBmeaned replaced by four bins of
             log1p at the author's typed-in edges, a gap outside the edges filled with the
             author's constants (cells 12, 14, 15); text columns but the first (Id) label
             encoded (cells 17, 18); SQB* and agesq dropped (cell 19); edjefe and edjefa
             as "equals the column's largest code", age and idhogar standardised (cell 20);
             integer columns of more than two values (age, agesq and SQB* aside) one-hot
             encoded and appended after the remaining columns, Id left out (cells 21, 22,
             25). The bin edges are quartiles the author read off `describe()` of the
             full Kaggle train and test (cell 13) and typed into cell 14; they are kept.
  model    — stacking (cells 27–29, 31–34, 40–42): CatBoost (500 iterations, lr 0.3,
             depth 5, l2 2, balanced class weights of cell 27), random forest (70 trees,
             depth 5, max_features 0.8, balanced), AdaBoost (70, lr 0.3), Bernoulli and
             Gaussian naive Bayes, 8-NN, MLP (50 units, batch 50, lr 0.0005, early
             stopping). Level 1 train: their class probabilities on the held-out fold of
             an unshuffled StratifiedKFold(5), in the author's column layout (class i of
             model j at i*7+j, cell 40); level 1 test: the same models refitted on all of
             the training part (cell 41); meta model RidgeClassifier with normalize=True
             and balanced class weights (cell 42). Targets are 1–4 shifted to 0–3 and back
             (cells 24, 43).

Not carried over: EDA and plots (cells 4, 5, 8, 11, 13, 16, the plots of 17, 36–38,
the count plot of 42), the t-SNE projection that only places points on those plots
(cell 26), and the per-model predictions of cells 28–34, which only feed the plots (the
weighted AdaBoost and naive Bayes fits of cells 30–32 are refitted without weights in
cells 40–41, as here); the submission file.

Seeds (decision 01.11 a): the forest, AdaBoost, the MLP and CatBoost take the model seed
(the author seeds none; CatBoost's own default is 0).
Behaviour on our data and today's libraries (20.10/7, 01.11 e): cell 25 cuts the one-hot
block at the 9557 rows of Kaggle's train; here at the length of the training part, as in
the original's patched run. scikit-learn 1.2 removed RidgeClassifier(normalize=True);
`NormalizedRidge` does what scikit-learn 0.20 did — centre by the class-weighted mean,
divide by each column's L2 norm about it (zero norms left at 1), then fit the ridge.
AdaBoost runs SAMME, the only algorithm left. Strings are object columns, as pandas read
them in 2018.

Evaluation: the competition's holdout is a fifth of the households, whole (20.10/9);
the model is trained on every row of the training part, as the author does, and macro F1
and predictions are taken on the holdout's heads of household, as the competition
scores them.
"""

import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.ensemble import AdaBoostClassifier, RandomForestClassifier
from sklearn.linear_model import RidgeClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.naive_bayes import BernoulliNB, GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler
from sklearn.utils.class_weight import compute_class_weight, compute_sample_weight

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "anktplwl91/introduction-to-model-stacking"
COMPETITION = "costa-rican-household-poverty-prediction"
TASK = "ordinal"
TARGET = "Target"
GROUP = "idhogar"
METRIC = "macro_f1"
MSS_COLUMNS = ("meaneduc", "SQBmeaned", "SQBdependency")  # 20.10/4, group key excluded
# The seven base models and the meta model are built inside fit, out of mpfi's reach.
MODEL_PARAMS = ("n_splits",)
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))

BINS = {
    'meaneduc': [0.0, 1.945910, 2.268684, 2.525729, 3.637586],
    'overcrowding': [0.133531, 0.693147, 0.916291, 1.098612, 2.639057],
    'SQBovercrowding': [0.020203, 0.693147, 1.178655, 1.609438, 5.135798],
    'SQBdependency': [0.0, 0.105361, 0.367725, 1.021651, 4.174387],
    'SQBmeaned': [0.0, 3.610918, 4.332194, 4.892227, 7.222566],
}
BIN_GAPS = {'meaneduc': 2, 'overcrowding': 2, 'SQBovercrowding': 2, 'SQBdependency': 1, 'SQBmeaned': 4}
N_BASE = 7
N_CLASSES = 4


class AuthorFeatures(BaseEstimator, TransformerMixin):
    """Cells 9–25 over every row at once, as the author's train+test frame."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorFeatures":
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        df = X.astype({c: object for c in X.columns if pd.api.types.is_string_dtype(X[c])})
        df = df.reset_index(drop=True).drop(['rez_esc', 'v18q1', 'v2a1'], axis=1)
        df = df.fillna({'SQBmeaned': df['SQBmeaned'].median(), 'meaneduc': df['meaneduc'].median()})
        int_cols = [col for col in df.columns if df[col].dtype == 'int64']
        object_cols = [col for col in df.columns if df[col].dtype == 'object']
        for col, edges in BINS.items():
            binned = pd.cut(np.log1p(df[col]), edges, labels=[1, 2, 3, 4], include_lowest=True)
            df[col] = binned.fillna(BIN_GAPS[col]).astype(float)
        for col in object_cols[1:]:
            df[col] = LabelEncoder().fit_transform(df[col].values)
        df = df.drop([col for col in df.columns if col[:3] == 'SQB'] + ['agesq'], axis=1)
        df['edjefe'] = (df['edjefe'] == df['edjefe'].max()) * 1
        df['edjefa'] = (df['edjefa'] == df['edjefa'].max()) * 1
        df['age'] = StandardScaler().fit_transform(df['age'].values.reshape((-1, 1)))
        df['idhogar'] = StandardScaler().fit_transform(df['idhogar'].values.reshape((-1, 1)))
        cat_cols = [col for col in int_cols if col[:3] != 'SQB' and col not in ('agesq', 'age')]
        onehot_cols = [col for col in cat_cols if len(df[col].unique()) > 2]
        onehot_arr = OneHotEncoder(sparse_output=False).fit_transform(df[onehot_cols].values)
        df = df.drop(onehot_cols, axis=1)
        rest = df[[col for col in df.columns if col not in ['Id', 'Target']]].to_numpy(dtype=float)
        return np.concatenate((rest, onehot_arr), axis=1)


class NormalizedRidge(ClassifierMixin, BaseEstimator):
    """RidgeClassifier(normalize=True, class_weight='balanced') as scikit-learn 0.20 fitted it."""

    def fit(self, X: np.ndarray, y: Any) -> "NormalizedRidge":
        X = np.asarray(X, dtype=float)
        offset = np.average(X, axis=0, weights=compute_sample_weight('balanced', y))
        scale = np.sqrt(((X - offset) ** 2).sum(axis=0))
        scale[scale == 0] = 1
        self.scale_ = scale
        self.ridge_ = RidgeClassifier(class_weight='balanced').fit(X / scale, y)
        self.classes_ = self.ridge_.classes_
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.ridge_.predict(np.asarray(X, dtype=float) / self.scale_)


class Stack(ClassifierMixin, BaseEstimator):
    """Cells 27–29, 31–34, 40–42: seven base models stacked by out-of-fold probabilities."""

    def __init__(self, n_splits: int = 5, random_state: int = 0) -> None:
        self.n_splits = n_splits
        self.random_state = random_state

    def _bases(self, class_weights: np.ndarray) -> list[Any]:
        seed = self.random_state
        return [
            CatBoostClassifier(iterations=500, learning_rate=0.3, depth=5, loss_function='MultiClass',
                               classes_count=4, logging_level='Silent', l2_leaf_reg=2, thread_count=4,
                               class_weights=class_weights, random_seed=seed),
            RandomForestClassifier(n_estimators=70, max_depth=5, max_features=0.8, n_jobs=N_JOBS,
                                   class_weight='balanced', random_state=seed),
            AdaBoostClassifier(n_estimators=70, learning_rate=0.3, random_state=seed),
            BernoulliNB(),
            GaussianNB(),
            KNeighborsClassifier(n_neighbors=8, weights='uniform', n_jobs=N_JOBS),
            MLPClassifier(hidden_layer_sizes=(50), batch_size=50, learning_rate='constant',
                          learning_rate_init=0.0005, early_stopping=True, random_state=seed),
        ]

    @staticmethod
    def _level1(models: list[Any], X: np.ndarray) -> np.ndarray:
        out = np.zeros((X.shape[0], N_CLASSES * N_BASE))
        for j, model in enumerate(models):
            proba = model.predict_proba(X)
            for i in range(N_CLASSES):
                out[:, i * N_BASE + j] = proba[:, i]
        return out

    def fit(self, X: np.ndarray, y: Any) -> "Stack":
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        class_weights = compute_class_weight('balanced', classes=np.sort(np.unique(y)), y=y)
        level1_train = np.zeros((X.shape[0], N_CLASSES * N_BASE))
        for tr_idx, te_idx in StratifiedKFold(n_splits=self.n_splits).split(X, y):
            fitted = [m.fit(X[tr_idx], y[tr_idx]) for m in self._bases(class_weights)]
            level1_train[te_idx] = self._level1(fitted, X[te_idx])
        self.models_ = [m.fit(X, y) for m in self._bases(class_weights)]
        self.meta_ = NormalizedRidge().fit(level1_train, y)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.meta_.predict(self._level1(self.models_, X))


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    return Pipeline([("features", AuthorFeatures()), ("model", Stack())])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed, group=GROUP)
    train, held = frame.loc[~test], frame.loc[test]
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    prepare, model = pipeline[:-1], pipeline.steps[-1][1]
    features = prepare.fit_transform(pd.concat([train, held]).drop(columns=[TARGET]))
    fit_rows, held_rows = features[:len(train)], features[len(train):]
    # The author's Target passes through a NaN-holding column, so the labels are floats (cell 24).
    model.fit(fit_rows, train[TARGET].to_numpy(dtype=float) - 1)
    heads = (held['parentesco1'] == 1).to_numpy()
    predicted = model.predict(held_rows[heads]).astype(int) + 1
    metric = f1_score(held[TARGET].to_numpy()[heads], predicted, average='macro')
    return RunResult(float(metric), held.index[heads].to_numpy(), predicted)
