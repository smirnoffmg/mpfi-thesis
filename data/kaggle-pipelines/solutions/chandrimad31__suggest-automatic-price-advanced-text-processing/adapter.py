"""CES adapter: Kaggle kernel chandrimad31/suggest-automatic-price-advanced-text-processing (E70).

mercari-price-suggestion-challenge: the price of a listing. The notebook's submitted
model re-expressed as a scikit-learn Pipeline; the notebook is not executed. Cell
numbers are those of suggest-automatic-price-advanced-text-processing.ipynb.

  clean    — train and test rows together (cell 62); item_description as str, so a
             missing one becomes "nan" before any fill (cell 76); category_name gaps
             "missing", brand_name gaps "None" (cells 78, 81); then in description and
             name: digits removed, punctuation removed, NLTK English stop words removed
             after lower-casing and splitting at single spaces, lower-cased (cells
             69–72, 84).
  features — stacked in the author's order (cells 92–93): shipping as is, then one-hot
             item_condition_id (pd.get_dummies of the category column, cell 92), TF-IDF
             of the description, 1–2-grams, English stop words, at most 55 000 terms
             (cell 90), LabelBinarizer of brand_name (cell 91), word counts of
             category_name (cell 89), word counts of the name, min_df 10 (cell 88).
             Fitted on every row at once, training part first, then the holdout, as the
             author fits on train and test together (cells 62, 88–94).
  model    — Ridge(solver "saga", fit_intercept False) on log1p(price) (cells 95, 98),
             fitted on the training rows of the last of three shuffled folds
             (KFold random_state 12345, cell 95: the loop leaves X_train of the last
             fold), predicting the test rows, back through expm1 (cell 108). The author
             leaves the saga solver's random_state unset; here it is the run's seed
             (01.11 a).

Not carried over: cells 15–60 (label-encoded copy of train and the Ridge, LightGBM
and XGBoost fitted on it; scores are only printed), the LightGBM and XGBoost on the
text features (cells 99–100; printed and plotted, the notebook submits the Ridge,
cells 101, 108), the stemmed copy of the descriptions (cells 76–77, never used), the
10 % sample and its LDA topic model (cells 64, 80, 83, 104–106; printed and plotted),
EDA and plots (cells 30–50, 102), the submission file (cell 109).

The NLTK stop words are the English list of the current nltk_data corpus (198 words),
written out here so that the adapter needs no corpus download.

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
RMSLE, predictions are prices.

Data: the competition's training frame as check-data built it (E65), cached as
<data_dir>/frame.parquet on first load (the same frame as the accepted sjoly123 adapter).
"""

import string
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelBinarizer, OneHotEncoder

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "chandrimad31/suggest-automatic-price-advanced-text-processing"
COMPETITION = "mercari-price-suggestion-challenge"
TASK = "regression"
TARGET = "price"
METRIC = "rmsle"
MSS_COLUMNS = ("name", "category_name", "brand_name")  # 20.10/4
SPLIT_SEED = kaggle.SPLIT_SEED
FOLD_SEED = 12345

STOP = ('a', 'about', 'above', 'after', 'again', 'against', 'ain', 'all', 'am', 'an', 'and', 'any', 'are', 'aren', "aren't", 'as', 'at', 'be', 'because', 'been', 'before', 'being', 'below', 'between', 'both', 'but', 'by', 'can', 'couldn', "couldn't", 'd', 'did', 'didn', "didn't", 'do', 'does', 'doesn', "doesn't", 'doing', 'don', "don't", 'down', 'during', 'each', 'few', 'for', 'from', 'further', 'had', 'hadn', "hadn't", 'has', 'hasn', "hasn't", 'have', 'haven', "haven't", 'having', 'he', "he'd", "he'll", 'her', 'here', 'hers', 'herself', "he's", 'him', 'himself', 'his', 'how', 'i', "i'd", 'if', "i'll", "i'm", 'in', 'into', 'is', 'isn', "isn't", 'it', "it'd", "it'll", "it's", 'its', 'itself', "i've", 'just', 'll', 'm', 'ma', 'me', 'mightn', "mightn't", 'more', 'most', 'mustn', "mustn't", 'my', 'myself', 'needn', "needn't", 'no', 'nor', 'not', 'now', 'o', 'of', 'off', 'on', 'once', 'only', 'or', 'other', 'our', 'ours', 'ourselves', 'out', 'over', 'own', 're', 's', 'same', 'shan', "shan't", 'she', "she'd", "she'll", "she's", 'should', 'shouldn', "shouldn't", "should've", 'so', 'some', 'such', 't', 'than', 'that', "that'll", 'the', 'their', 'theirs', 'them', 'themselves', 'then', 'there', 'these', 'they', "they'd", "they'll", "they're", "they've", 'this', 'those', 'through', 'to', 'too', 'under', 'until', 'up', 've', 'very', 'was', 'wasn', "wasn't", 'we', "we'd", "we'll", "we're", 'were', 'weren', "weren't", "we've", 'what', 'when', 'where', 'which', 'while', 'who', 'whom', 'why', 'will', 'with', 'won', "won't", 'wouldn', "wouldn't", 'y', 'you', "you'd", "you'll", 'your', "you're", 'yours', 'yourself', 'yourselves', "you've")  # noqa: E501
STOP_LIST = list(STOP)


def remove_punctuation(sentence: str) -> str:
    return sentence.translate(str.maketrans('', '', string.punctuation))


def remove_digits(x: str) -> str:
    return ''.join([i for i in x if not i.isdigit()])


def remove_stop_words(x: str) -> str:
    return ' '.join([i for i in x.lower().split(' ') if i not in STOP_LIST])


def to_lower(x: str) -> str:
    return x.lower()


class Clean(BaseEstimator, TransformerMixin):
    """Cells 76, 78, 81 and 84 on the rows given."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "Clean":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = X.astype({c: object for c in X.columns if pd.api.types.is_string_dtype(X[c])})
        out['item_description'] = out['item_description'].astype(str)
        out['category_name'] = out['category_name'].fillna(value='missing')
        out['brand_name'] = out['brand_name'].fillna(value='None')
        for column in ('item_description', 'name'):
            for step in (remove_digits, remove_punctuation, remove_stop_words, to_lower):
                out[column] = out[column].apply(step)
        return out


class Binarize(BaseEstimator, TransformerMixin):
    """LabelBinarizer(sparse_output=True) of one column (cell 91)."""

    def fit(self, X: Any, y: Any = None) -> "Binarize":
        self.binarizer_ = LabelBinarizer(sparse_output=True).fit(np.asarray(X))
        return self

    def transform(self, X: Any) -> Any:
        return self.binarizer_.transform(np.asarray(X))


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    features = ColumnTransformer(
        [
            # pd.get_dummies keeps the untouched shipping column before the dummies.
            ("shipping", "passthrough", ["shipping"]),
            ("condition", OneHotEncoder(handle_unknown="ignore"), ["item_condition_id"]),
            (
                "description",
                TfidfVectorizer(max_features=55000, ngram_range=(1, 2), stop_words='english'),
                "item_description",
            ),
            ("brand", Binarize(), "brand_name"),
            ("category", CountVectorizer(), "category_name"),
            ("name", CountVectorizer(min_df=10), "name"),
        ],
        sparse_threshold=1.0,
    )
    model = Ridge(solver="saga", fit_intercept=False, random_state=0)
    return Pipeline([("clean", Clean()), ("features", features), ("model", model)])


def rmsle(y: Any, y0: Any) -> float:
    return float(np.sqrt(np.mean(np.power(np.log1p(y) - np.log1p(y0), 2))))


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    train, held = frame.loc[~test], frame.loc[test]
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    prepare, model = pipeline[:-1], pipeline.steps[-1][1]
    features = prepare.fit_transform(pd.concat([train, held]).drop(columns=[TARGET]))
    n_train = len(train)
    X_train, X_test = features[:n_train], features[n_train:]
    folds = list(KFold(n_splits=3, shuffle=True, random_state=FOLD_SEED).split(X_train))
    rows = folds[-1][0]
    y = np.log1p(train[TARGET].to_numpy())
    model.fit(X_train[rows], y[rows])
    prices = np.expm1(model.predict(X_test))
    return RunResult(rmsle(held[TARGET], prices), held.index.to_numpy(), prices)
