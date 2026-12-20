"""CES adapter: Kaggle kernel rumbok/ridge-lb-0-41944 (E70, 05.11.2026).

mercari-price-suggestion-challenge: the price of a listing. The kernel's script
re-expressed as a scikit-learn Pipeline; the script itself is not executed. Line
numbers are those of ridge-lb-0-41944.py.

  prepare  — the author's preprocess_pandas after the price filter (l. 458–504):
             has_category, category_name lowered and split at "/" into three levels and
             level 1 + level 2 (split_cat, l. 361–367), has_brand, level + condition
             strings (l. 469–471), name, brand and description lowered with gaps "",
             "No description yet" kept as written (l. 474–485; the lowered text never
             equals it), karats and units normalized by regex (preprocess_regex,
             l. 430–443, called l. 491), empty brands filled from the first words of name
             and description by exact lookup in the brands seen (brands_filling, l. 370–427,
             SymSpell at edit distance 0, l. 24–317, called l. 493), brand appended to the
             name, levels, name and brand appended to the description (l. 496–504).
  features — the author's FeatureUnion (l. 563–643): hashed 1–2-grams of the name and
             hashed category levels (2**27 features, columns kept that are nonzero in at
             least 2 rows, DropColumnsByDf l. 339–354), brand and the three
             level + condition strings as token counts with min_df 2, one-hot has_brand,
             shipping and item_condition_id on their category codes (ItemSelector,
             l. 320–336), hashed 1–3-grams of the description (float32), then
             TfidfTransformer over all of it (l. 645–651).
  columns  — columns nonzero in both the training rows and the predicted rows
             (intersect_drop_columns, l. 512–519, called l. 664).
  model    — Ridge(solver auto, alpha 0.4, max_iter 200, tol 0.01) on log1p(price) of
             training rows priced above 0 (l. 447, 451, 668–669), predictions back through
             expm1 and negatives set to 0 (l. 675–676).

The author fits every step before the model on the training rows and the test rows
together (`merge`, l. 452; the brand list of brands_filling, the vectorizers, TF-IDF and
the column intersection all see the test rows), and so does `run`: the steps are fitted
on the training part (priced above 0) followed by the holdout's features, the author's
row order and index (two RangeIndexes), then the training rows are sliced off for the
model. item_condition_id and shipping are categories of their text, as the author's
read_table(dtype='category') gives them, each part on its own before the concatenation.

Behaviour on today's libraries (20.10/7), the same as the E71 check gives the original:
str.replace takes regex=True (pandas 2 made regex=False the default, which would leave
the karat and unit rules a no-op without an error); category codes leave the
ItemSelector through to_numpy() (pandas no longer indexes a Series with [:, None]);
Ridge has no `normalize` parameter (the author's False is the old default); the six stop
words are a list (scikit-learn now refuses a frozenset; it makes a set of them itself). Ridge auto
on a sparse matrix with an intercept is sparse_cg, which draws nothing: the model seed
reaches Ridge's random_state and changes nothing.

Not carried over: the timing prints of ItemSelector and the prints of brands_filling
and SymSpell (they feed nothing); find_in_str_ss2 and SymSpell.create_dictionary, which
the script never calls; the submission file (l. 677).

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
RMSLE, predictions are prices.

Data: the competition's training frame as check-data built it (E65), cached as
<data_dir>/frame.parquet on first load.
"""

import gc
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from pandas.api.types import is_numeric_dtype
from scipy.sparse import csr_matrix
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import CountVectorizer, HashingVectorizer, TfidfTransformer
from sklearn.linear_model import Ridge
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import OneHotEncoder

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "rumbok/ridge-lb-0-41944"
COMPETITION = "mercari-price-suggestion-challenge"
TASK = "regression"
TARGET = "price"
METRIC = "rmsle"
MSS_COLUMNS = ("name", "category_name", "brand_name")  # 20.10/4
SPLIT_SEED = kaggle.SPLIT_SEED

STOPWORDS = ['the', 'a', 'an', 'is', 'it', 'this', ]
BRAND_WORD = r"[a-z0-9*/+\-'’?!.,|&%®™ôèéü]+"
TWO_WORDS = r"^[a-z0-9*/+\-'’?!.,|&%®™ôèéü]+\s[a-z0-9*/+\-'’?!.,|&%®™ôèéü]+"


def dameraulevenshtein(seq1: Any, seq2: Any) -> int:
    oneago = None
    thisrow = list(range(1, len(seq2) + 1)) + [0]
    for x in range(len(seq1)):
        twoago, oneago, thisrow = (oneago, thisrow, [0] * len(seq2) + [x + 1])
        for y in range(len(seq2)):
            delcost = oneago[y] + 1
            addcost = thisrow[y - 1] + 1
            subcost = oneago[y - 1] + (seq1[x] != seq2[y])
            thisrow[y] = min(delcost, addcost, subcost)
            if (x > 0 and y > 0 and seq1[x] == seq2[y - 1]
                    and seq1[x - 1] == seq2[y] and seq1[x] != seq2[y]):
                thisrow[y] = min(thisrow[y], twoago[y - 2] + 1)
    return thisrow[len(seq2) - 1]


class SymSpell:
    """The author's SymSpell (l. 73–317), prints removed."""

    def __init__(self, max_edit_distance: int = 3, verbose: int = 0) -> None:
        self.max_edit_distance = max_edit_distance
        self.verbose = verbose
        self.dictionary: dict[str, Any] = {}
        self.longest_word_length = 0

    def get_deletes_list(self, w: str) -> list[str]:
        deletes: list[str] = []
        queue = [w]
        for d in range(self.max_edit_distance):
            temp_queue: list[str] = []
            for word in queue:
                if len(word) > 1:
                    for c in range(len(word)):
                        word_minus_c = word[:c] + word[c + 1:]
                        if word_minus_c not in deletes:
                            deletes.append(word_minus_c)
                        if word_minus_c not in temp_queue:
                            temp_queue.append(word_minus_c)
            queue = temp_queue
        return deletes

    def create_dictionary_entry(self, w: str) -> bool:
        new_real_word_added = False
        if w in self.dictionary:
            self.dictionary[w] = (self.dictionary[w][0], self.dictionary[w][1] + 1)
        else:
            self.dictionary[w] = ([], 1)
            self.longest_word_length = max(self.longest_word_length, len(w))
        if self.dictionary[w][1] == 1:
            new_real_word_added = True
            deletes = self.get_deletes_list(w)
            for item in deletes:
                if item in self.dictionary:
                    self.dictionary[item][0].append(w)
                else:
                    self.dictionary[item] = ([w], 0)
        return new_real_word_added

    def create_dictionary_from_arr(self, arr: Any, token_pattern: str = r'[a-z]+') -> dict[str, Any]:
        for line in arr:
            words = re.findall(token_pattern, line.lower())
            for word in words:
                self.create_dictionary_entry(word)
        return self.dictionary

    def get_suggestions(self, string: str, silent: bool = False) -> Any:
        if (len(string) - self.longest_word_length) > self.max_edit_distance:
            return []
        suggest_dict: dict[str, Any] = {}
        min_suggest_len: float = float('inf')
        queue = [string]
        q_dictionary: dict[str, None] = {}
        while len(queue) > 0:
            q_item = queue[0]
            queue = queue[1:]
            if ((self.verbose < 2) and (len(suggest_dict) > 0) and
                    ((len(string) - len(q_item)) > min_suggest_len)):
                break
            if (q_item in self.dictionary) and (q_item not in suggest_dict):
                if self.dictionary[q_item][1] > 0:
                    assert len(string) >= len(q_item)
                    suggest_dict[q_item] = (self.dictionary[q_item][1],
                                            len(string) - len(q_item))
                    if (self.verbose < 2) and (len(string) == len(q_item)):
                        break
                    elif (len(string) - len(q_item)) < min_suggest_len:
                        min_suggest_len = len(string) - len(q_item)
                for sc_item in self.dictionary[q_item][0]:
                    if sc_item not in suggest_dict:
                        assert len(sc_item) > len(q_item)
                        assert len(q_item) <= len(string)
                        if len(q_item) == len(string):
                            assert q_item == string
                            item_dist = len(sc_item) - len(q_item)
                        assert sc_item != string
                        item_dist = dameraulevenshtein(sc_item, string)
                        if (self.verbose < 2) and (item_dist > min_suggest_len):
                            pass
                        elif item_dist <= self.max_edit_distance:
                            assert sc_item in self.dictionary
                            suggest_dict[sc_item] = (self.dictionary[sc_item][1], item_dist)
                            if item_dist < min_suggest_len:
                                min_suggest_len = item_dist
                        if self.verbose < 2:
                            suggest_dict = {k: v for k, v in suggest_dict.items() if v[1] <= min_suggest_len}
            assert len(string) >= len(q_item)
            if (self.verbose < 2) and ((len(string) - len(q_item)) > min_suggest_len):
                pass
            elif (len(string) - len(q_item)) < self.max_edit_distance and len(q_item) > 1:
                for c in range(len(q_item)):
                    word_minus_c = q_item[:c] + q_item[c + 1:]
                    if word_minus_c not in q_dictionary:
                        queue.append(word_minus_c)
                        q_dictionary[word_minus_c] = None
        as_list = suggest_dict.items()
        outlist = sorted(as_list, key=lambda x: (x[1][1], -x[1][0]))
        if self.verbose == 0:
            return outlist[0]
        return outlist

    def best_word(self, s: str, silent: bool = False) -> Any:
        try:
            return self.get_suggestions(s, silent)[0]
        except:  # noqa: E722 — the author's bare except: no suggestion is None
            return None


def split_cat(text: str) -> tuple[str, str, str, str]:
    try:
        cats = text.split("/")
        return cats[0], cats[1], cats[2], cats[0] + '/' + cats[1]
    except:  # noqa: E722 — the author's bare except
        return 'other', 'other', 'other', 'other/other'


def brands_filling(dataset: pd.DataFrame) -> None:
    vc = dataset['brand_name'].value_counts()
    brands = vc[vc > 0].index
    many_w_brands = brands[brands.str.contains(' ')]
    one_w_brands = brands[~brands.str.contains(' ')]

    ss2 = SymSpell(max_edit_distance=0)
    ss2.create_dictionary_from_arr(many_w_brands, token_pattern=r'.+')
    ss1 = SymSpell(max_edit_distance=0)
    ss1.create_dictionary_from_arr(one_w_brands, token_pattern=r'.+')

    def find_in_list_ss1(words: list[str]) -> str:
        for doc_word in words:
            if ss1.best_word(doc_word, silent=True) is not None:
                return doc_word
        return ''

    def find_in_list_ss2(words: list[str]) -> str:
        for doc_word in words:
            if ss2.best_word(doc_word, silent=True) is not None:
                return doc_word
        return ''

    n_name = dataset[dataset['brand_name'] == '']['name'].str.findall(pat=TWO_WORDS)
    dataset.loc[dataset['brand_name'] == '', 'brand_name'] = [find_in_list_ss2(row) for row in n_name]
    n_desc = dataset[dataset['brand_name'] == '']['item_description'].str.findall(pat=TWO_WORDS)
    dataset.loc[dataset['brand_name'] == '', 'brand_name'] = [find_in_list_ss2(row) for row in n_desc]
    n_name = dataset[dataset['brand_name'] == '']['name'].str.findall(pat=BRAND_WORD)
    dataset.loc[dataset['brand_name'] == '', 'brand_name'] = [find_in_list_ss1(row) for row in n_name]
    desc_lower = dataset[dataset['brand_name'] == '']['item_description'].str.findall(pat=BRAND_WORD)
    dataset.loc[dataset['brand_name'] == '', 'brand_name'] = [find_in_list_ss1(row) for row in desc_lower]
    del ss1, ss2
    gc.collect()


def preprocess_regex(dataset: pd.DataFrame) -> None:
    karats_regex = r'(\d)([\s-]?)(karat|karats|carat|carats|kt)([^\w])'
    karats_repl = r'\1k\4'
    unit_regex = r'(\d+)[\s-]([a-z]{2})(\s)'
    unit_repl = r'\1\2\3'
    dataset['name'] = dataset['name'].str.replace(karats_regex, karats_repl, regex=True)
    dataset['item_description'] = dataset['item_description'].str.replace(karats_regex, karats_repl, regex=True)
    dataset['name'] = dataset['name'].str.replace(unit_regex, unit_repl, regex=True)
    dataset['item_description'] = dataset['item_description'].str.replace(unit_regex, unit_repl, regex=True)


class AuthorPrepare(BaseEstimator, TransformerMixin):
    """preprocess_pandas after the price filter and the concatenation (l. 458–504)."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorPrepare":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        merge = X.copy()
        merge['has_category'] = (merge['category_name'].notnull()).astype('category')
        merge['category_name'] = merge['category_name'] \
            .fillna('other/other/other') \
            .str.lower() \
            .astype(str)
        merge['general_cat'], merge['subcat_1'], merge['subcat_2'], merge['gen_subcat1'] = \
            zip(*merge['category_name'].apply(lambda x: split_cat(x)))
        merge['has_brand'] = (merge['brand_name'].notnull()).astype('category')
        merge['gencat_cond'] = merge['general_cat'].map(str) + '_' + merge['item_condition_id'].astype(str)
        merge['subcat_1_cond'] = merge['subcat_1'].map(str) + '_' + merge['item_condition_id'].astype(str)
        merge['subcat_2_cond'] = merge['subcat_2'].map(str) + '_' + merge['item_condition_id'].astype(str)
        merge['name'] = merge['name'].fillna('').str.lower().astype(str)
        merge['brand_name'] = merge['brand_name'].fillna('').str.lower().astype(str)
        merge['item_description'] = merge['item_description'] \
            .fillna('') \
            .str.lower() \
            .replace(to_replace='No description yet', value='')
        preprocess_regex(merge)
        brands_filling(merge)
        merge['name'] = merge['name'] + ' ' + merge['brand_name']
        merge['item_description'] = merge['item_description'] \
            + ' ' + merge['name'] \
            + ' ' + merge['subcat_1'] \
            + ' ' + merge['subcat_2'] \
            + ' ' + merge['general_cat'] \
            + ' ' + merge['brand_name']
        return merge


class ItemSelector(BaseEstimator, TransformerMixin):
    def __init__(self, field: str) -> None:
        self.field = field

    def fit(self, x: Any, y: Any = None) -> "ItemSelector":
        return self

    def transform(self, dataframe: pd.DataFrame) -> Any:
        dt = dataframe[self.field].dtype
        if isinstance(dt, pd.CategoricalDtype):
            return dataframe[self.field].cat.codes.to_numpy()[:, None]
        elif is_numeric_dtype(dt):
            return dataframe[self.field][:, None]  # never reached here: both one-hot columns are categories
        else:
            return dataframe[self.field]


class DropColumnsByDf(BaseEstimator, TransformerMixin):
    def __init__(self, min_df: int = 1, max_df: float = 1.0) -> None:
        self.min_df = min_df
        self.max_df = max_df

    def fit(self, X: Any, y: Any = None) -> "DropColumnsByDf":
        m = X.tocsc()
        self.nnz_cols = ((m != 0).sum(axis=0) >= self.min_df).A1
        if self.max_df < 1.0:
            max_df = m.shape[0] * self.max_df
            self.nnz_cols = self.nnz_cols & ((m != 0).sum(axis=0) <= max_df).A1
        return self

    def transform(self, X: Any, y: Any = None) -> Any:
        m = X.tocsc()
        return m[:, self.nnz_cols]


def intersect_drop_columns(train: csr_matrix, valid: csr_matrix, min_df: int = 0) -> tuple[Any, Any]:
    t = train.tocsc()
    v = valid.tocsc()
    nnz_train = ((t != 0).sum(axis=0) >= min_df).A1
    nnz_valid = ((v != 0).sum(axis=0) >= min_df).A1
    nnz_cols = nnz_train & nnz_valid
    return t[:, nnz_cols], v[:, nnz_cols]


def _counts(field: str) -> Pipeline:
    return Pipeline([
        ('select', ItemSelector(field)),
        ('transform', CountVectorizer(token_pattern='.+', min_df=2, lowercase=False)),
    ])


def _one_hot(field: str) -> Pipeline:
    return Pipeline([('select', ItemSelector(field)), ('ohe', OneHotEncoder())])


def build_pipeline() -> Pipeline:
    vectorizer = FeatureUnion([
        ('name', Pipeline([
            ('select', ItemSelector('name')),
            ('transform', HashingVectorizer(ngram_range=(1, 2), n_features=2 ** 27, norm='l2',
                                            lowercase=False, stop_words=STOPWORDS)),
            ('drop_cols', DropColumnsByDf(min_df=2)),
        ])),
        ('category_name', Pipeline([
            ('select', ItemSelector('category_name')),
            ('transform', HashingVectorizer(ngram_range=(1, 1), token_pattern='.+', tokenizer=split_cat,
                                            n_features=2 ** 27, norm='l2', lowercase=False)),
            ('drop_cols', DropColumnsByDf(min_df=2)),
        ])),
        ('brand_name', _counts('brand_name')),
        ('gencat_cond', _counts('gencat_cond')),
        ('subcat_1_cond', _counts('subcat_1_cond')),
        ('subcat_2_cond', _counts('subcat_2_cond')),
        ('has_brand', _one_hot('has_brand')),
        ('shipping', _one_hot('shipping')),
        ('item_condition_id', _one_hot('item_condition_id')),
        ('item_description', Pipeline([
            ('select', ItemSelector('item_description')),
            ('hash', HashingVectorizer(ngram_range=(1, 3), n_features=2 ** 27, dtype=np.float32, norm='l2',
                                       lowercase=False, stop_words=STOPWORDS)),
            ('drop_cols', DropColumnsByDf(min_df=2)),
        ])),
    ], n_jobs=1)
    return Pipeline([
        ('prepare', AuthorPrepare()),
        ('features', vectorizer),
        ('tfidf', TfidfTransformer()),
        ('model', Ridge(solver='auto', fit_intercept=True, alpha=0.4, max_iter=200, tol=0.01)),
    ])


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def _as_read(part: pd.DataFrame) -> pd.DataFrame:
    """The author's read_table(dtype={'item_condition_id': 'category', 'shipping': 'category'})."""
    part = part.reset_index(drop=True)
    for c in ('item_condition_id', 'shipping'):
        part[c] = part[c].astype(str).astype('category')
    return part


def rmsle(y: Any, p: Any) -> float:
    return float(np.sqrt(np.mean(np.power(np.log1p(y) - np.log1p(p), 2))))


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    train = frame.loc[~test & (frame[TARGET] > 0.0)]
    columns = [c for c in frame.columns if c not in (TARGET, "train_id")]
    merge = pd.concat([_as_read(train[columns]), _as_read(frame.loc[test, columns])])
    prepare, model = pipeline[:-1], pipeline.steps[-1][1]
    X = prepare.fit_transform(merge)
    n_train = len(train)
    X_train, X_test = intersect_drop_columns(X[:n_train], X[n_train:], min_df=1)
    model.fit(X_train, np.log1p(train[TARGET]))
    prices = np.expm1(model.predict(X_test))
    prices[prices < 0.0] = 0.0
    return RunResult(rmsle(frame.loc[test, TARGET], prices), frame.index[test].to_numpy(), prices)
