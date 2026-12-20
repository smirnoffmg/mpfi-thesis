"""CES adapter: Kaggle kernel jxtz518/applied-machine-learning-is-feature-engineering (E70, 05.11.2026).

costa-rican-household-poverty-prediction: the poverty level of a household, scored on
heads of household. The notebook's vote of LightGBM models re-expressed as a scikit-learn
Pipeline; the notebook is not executed. Cell numbers are those of the .ipynb.

  features — the author's feature code, kept as written, over the training part and the
             holdout together, as the author joins train and test (cell 15): yes/no of
             dependency, edjefe, edjefa as 1/0 (cell 11); v18q1 gaps 0, rent 0 for owners,
             a rent-missing flag, the remaining rent gaps filled with tipovivi3, rez_esc
             0 outside ages 7–19, its missing flag, gaps 0, capped at 5 (cells 51–73);
             heads of household with the household columns of cells 76–79, electricity
             code, wall/roof/floor codes, warning, bonus and per-capita columns, area2
             dropped, the v14a/sanitario1 rule (cells 81–90); min, max, sum, count, std
             and range of the individual columns per household (cells 91–95); the ratio
             columns of cells 99–101; num_over_18 (cell 102, see below); inf as a gap,
             the columns of cell 107 dropped, gaps 0 (cells 105–110).
  model    — cells 113–143: the correlation filter of cell 113 (threshold 1, drops a column
             only where a correlation exceeds 1 in floating point), RFECV with a
             RandomForest (100 trees, step 1, 3 folds, macro F1; cells 117–122), then
             four 5-fold LightGBM averages (cell 127 `model_gbm`, cell 132 `model_gbm_2`):
             s1 = s2 = hyp1 with the learning-rate decay of cell 125, folds seeded 103;
             s3 = the default parameters of `model_gbm` on the RFECV features, folds 101;
             s4 = hyp3 without the decay, folds 103; each LGBMClassifier multiclass,
             class_weight balanced, up to 10000 trees, early stopping after 300 rounds on
             the validation fold (multi_logloss and the author's macro F1). The submission
             is the row-wise mode of s1, s2, s4, s3, s4 (cells 134–143).

Author behaviour kept (01.11/02.11 rules and 20.10/7):
  - num_over_18 (cell 102) selects heads with a boolean Series of *individuals*
    (`train.age >= 18`), which pandas aligns by index label: the head at position p of the
    training part takes the age of individual p of the training part; the head at
    position p of `final` in the holdout takes individual p of the holdout. Kaggle's test
    had more individuals than any head position; our holdout has fewer, so positions past
    its end raise in pandas. The same minimal patch in adapter and original: those heads
    count as not selected (02.11 e). The groupby count is assigned to one column as its
    first column (`.iloc[:, 0]`), as in the accepted skooch/xgboost.
  - The vote (cell 137) is `mode(axis=1)` over every column of `suball_2`, including `Id`
    and the `index` column added in cell 136: the row number votes too, so in holdout
    rows 1–4 it adds one vote to that class (decides ties there); s1 and s2 are the same
    model, so the Id string never wins. Ties go to the smaller class, as pandas sorts modes.
  - The label correction of cell 45 changes `train` after `data` was built (cell 15), so it
    reaches no model; not carried over.

Today's libraries (20.10/7), as in the E71 original: `agg` with a list drops the columns
for which a function fails (Id, a string; rez_esc-missing, a bool whose range subtracts
booleans), as pandas of 2018 dropped nuisance columns; LightGBM 4 hands a multiclass
custom metric a (n, classes) matrix where LightGBM 3 gave a flat class-major vector, so
the author's `reshape(n_classes, -1)` is applied to the transpose; early stopping as a
callback; the s3/s4 merge of cell 134 gets distinct suffixes. The forest predicts with
one thread (summing trees on threads changes the last bit, and ties, between runs).

Not carried over: EDA and plots (cells 4–13, 21–43, 47–50, 53–58, 63, 66, 72, 119),
the demo trees of cells 17–19, feature importances, the csv file.

Seeds: the run's model seed replaces random_state=10 of the forest and of every
LGBMClassifier; the fold seeds 103 and 101 the author fixed stay fixed.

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
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import RFECV
from sklearn.metrics import f1_score, make_scorer
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "jxtz518/applied-machine-learning-is-feature-engineering"
COMPETITION = "costa-rican-household-poverty-prediction"
TASK = "ordinal"
TARGET = "Target"
GROUP = "idhogar"
METRIC = "macro_f1"
MSS_COLUMNS = ("meaneduc", "SQBmeaned", "SQBdependency")  # 20.10/4, group key excluded
MODEL_PARAMS = ("rfe_trees",)
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))
ROW = "_row_in_part"  # position of a head's individual in its part; feeds only the vote

IND_BOOL = ['v18q', 'dis', 'male', 'female', 'estadocivil1', 'estadocivil2', 'estadocivil3',
            'estadocivil4', 'estadocivil5', 'estadocivil6', 'estadocivil7',
            'parentesco1', 'parentesco2', 'parentesco3', 'parentesco4', 'parentesco5',
            'parentesco6', 'parentesco7', 'parentesco8', 'parentesco9', 'parentesco10',
            'parentesco11', 'parentesco12', 'instlevel1', 'instlevel2', 'instlevel3',
            'instlevel4', 'instlevel5', 'instlevel6', 'instlevel7', 'instlevel8',
            'instlevel9', 'mobilephone', 'rez_esc-missing']
IND_ORDERED = ['rez_esc', 'escolari', 'age']
HH_BOOL = ['hacdor', 'hacapo', 'v14a', 'refrig', 'paredblolad', 'paredzocalo',
           'paredpreb', 'pisocemento', 'pareddes', 'paredmad',
           'paredzinc', 'paredfibras', 'paredother', 'pisomoscer', 'pisoother',
           'pisonatur', 'pisonotiene', 'pisomadera',
           'techozinc', 'techoentrepiso', 'techocane', 'techootro', 'cielorazo',
           'abastaguadentro', 'abastaguafuera', 'abastaguano',
           'public', 'planpri', 'noelec', 'coopele', 'sanitario1',
           'sanitario2', 'sanitario3', 'sanitario5', 'sanitario6',
           'energcocinar1', 'energcocinar2', 'energcocinar3', 'energcocinar4',
           'elimbasu1', 'elimbasu2', 'elimbasu3', 'elimbasu4',
           'elimbasu5', 'elimbasu6', 'epared1', 'epared2', 'epared3',
           'etecho1', 'etecho2', 'etecho3', 'eviv1', 'eviv2', 'eviv3',
           'tipovivi1', 'tipovivi2', 'tipovivi3', 'tipovivi4', 'tipovivi5',
           'computer', 'television', 'lugar1', 'lugar2', 'lugar3',
           'lugar4', 'lugar5', 'lugar6', 'area1', 'area2', 'v2a1-missing']
HH_ORDERED = ['rooms', 'r4h1', 'r4h2', 'r4h3', 'r4m1', 'r4m2', 'r4m3', 'r4t1', 'r4t2',
              'r4t3', 'v18q1', 'tamhog', 'tamviv', 'hhsize', 'hogar_nin',
              'hogar_adul', 'hogar_mayor', 'hogar_total', 'bedrooms', 'qmobilephone']
HH_CONT = ['v2a1', 'dependency', 'edjefe', 'edjefa', 'meaneduc', 'overcrowding']
ID_ = ['Id', 'idhogar']
NEEDLESS = ['r4t3', 'tamhog', 'tamviv', 'hhsize', 'v14a']

HYP1 = {'colsample_bytree': 0.88, 'learning_rate': 0.08, 'min_child_samples': 90, 'num_leaves': 34,
        'subsample': 0.94, 'reg_lambda': 0.5, 'class_weight': 'balanced'}
HYP3 = {'colsample_bytree': 0.78, 'learning_rate': 0.08, 'min_child_samples': 45, 'num_leaves': 14,
        'subsample': 0.64, 'reg_lambda': 0.1, 'class_weight': 'balanced'}
DEFAULT = {'colsample_bytree': 0.88, 'learning_rate': 0.028, 'min_child_samples': 10, 'num_leaves': 36,
           'subsample': 0.54, 'class_weight': 'balanced'}


def _range(x: pd.Series) -> Any:
    return x.max() - x.min()


_range.__name__ = 'range_'


def _agg_dropping_failures(grouped: Any, columns: list[str], funcs: list[Any]) -> pd.DataFrame:
    parts, keys = [], []
    for column in columns:
        try:
            parts.append(grouped[column].agg(funcs))
        except (TypeError, ValueError):
            continue
        keys.append(column)
    return pd.concat(parts, axis=1, keys=keys)


def _clean(data: pd.DataFrame) -> pd.DataFrame:
    data = data.copy()
    yes_no = {'yes': 1, 'no': 0}
    for c in ['dependency', 'edjefe', 'edjefa']:
        data[c] = data[c].astype(object).replace(yes_no).astype(np.float64)
    data['v18q1'] = data['v18q1'].fillna(0)
    data.loc[(data['tipovivi1'] == 1), 'v2a1'] = 0
    data['v2a1-missing'] = data['v2a1'].isnull()
    data['v2a1'] = data['v2a1'].fillna(value=data['tipovivi3'])
    data.loc[((data['age'] > 19) | (data['age'] < 7)) & (data['rez_esc'].isnull()), 'rez_esc'] = 0
    data['rez_esc-missing'] = data['rez_esc'].isnull()
    data['rez_esc'] = data['rez_esc'].fillna(0)
    data.loc[data['rez_esc'] > 5, 'rez_esc'] = 5
    return data


def _heads(data: pd.DataFrame) -> pd.DataFrame:
    heads = data.loc[data['parentesco1'] == 1, :]
    heads = heads[ID_ + [ROW] + HH_BOOL + HH_CONT + HH_ORDERED].copy()
    elec = []
    for _, row in heads.iterrows():
        if row['noelec'] == 1:
            elec.append(0)
        elif row['coopele'] == 1:
            elec.append(1)
        elif row['public'] == 1:
            elec.append(2)
        elif row['planpri'] == 1:
            elec.append(3)
        else:
            elec.append(np.nan)
    heads['elec'] = elec
    heads['elec-missing'] = heads['elec'].isnull()
    heads = heads.drop(columns='area2')
    heads['walls'] = np.argmax(np.array(heads[['epared1', 'epared2', 'epared3']]), axis=1)
    heads['roof'] = np.argmax(np.array(heads[['etecho1', 'etecho2', 'etecho3']]), axis=1)
    heads['floor'] = np.argmax(np.array(heads[['eviv1', 'eviv2', 'eviv3']]), axis=1)
    heads['walls+roof+floor'] = heads['walls'] + heads['roof'] + heads['floor']
    heads['warning'] = 1 * (heads['sanitario1'] + (heads['elec'] == 0) + heads['pisonotiene']
                            + heads['abastaguano'] + (heads['cielorazo'] == 0))
    heads['bonus'] = 1 * (heads['refrig'] + heads['computer'] + (heads['v18q1'] > 0) + heads['television'])
    heads['phones-per-capita'] = heads['qmobilephone'] / heads['tamviv']
    heads['tablets-per-capita'] = heads['v18q1'] / heads['tamviv']
    heads['rooms-per-capita'] = heads['rooms'] / heads['tamviv']
    heads['rent-per-capita'] = heads['v2a1'] / heads['tamviv']
    heads.loc[(heads.v14a == 1) & (heads.sanitario1 == 1) & (heads.abastaguano == 0), "v14a"] = 0
    heads.loc[(heads.v14a == 1) & (heads.sanitario1 == 1) & (heads.abastaguano == 0), "sanitario1"] = 0
    return heads


def _individuals(data: pd.DataFrame) -> pd.DataFrame:
    ind = data[ID_ + IND_BOOL + IND_ORDERED].copy()
    ind['escolari/age'] = ind['escolari'] / ind['age']
    grouped = ind.groupby('idhogar')
    columns = [c for c in ind.columns if c != 'idhogar']
    ind_agg = _agg_dropping_failures(grouped, columns, ['min', 'max', 'sum', 'count', 'std', _range])
    new_col = []
    for c in ind_agg.columns.levels[0]:
        for stat in ind_agg.columns.levels[1]:
            new_col.append(f'{c}-{stat}')
    ind_agg.columns = new_col
    return ind_agg


def _ratios(s: pd.DataFrame) -> pd.DataFrame:
    s['adult'] = s['hogar_adul'] - s['hogar_mayor']
    s['dependency_count'] = s['hogar_nin'] + s['hogar_mayor']
    s['dependency'] = s['dependency_count'] / s['adult']
    s['child_percent'] = s['hogar_nin'] / s['hogar_total']
    s['elder_percent'] = s['hogar_mayor'] / s['hogar_total']
    s['adult_percent'] = s['hogar_adul'] / s['hogar_total']
    s['rent_per_adult'] = s['v2a1'] / s['hogar_adul']
    s['rent_per_person'] = s['v2a1'] / s['hhsize']
    s['overcrowding_room_and_bedroom'] = (s['hacdor'] + s['hacapo']) / 2
    s['r4h1_percent_in_male'] = s['r4h1'] / s['r4h3']
    s['r4m1_percent_in_female'] = s['r4m1'] / s['r4m3']
    s['r4h1_percent_in_total'] = s['r4h1'] / s['hhsize']
    s['r4m1_percent_in_total'] = s['r4m1'] / s['hhsize']
    s['r4t1_percent_in_total'] = s['r4t1'] / s['hhsize']
    s['rent_per_room'] = s['v2a1'] / s['rooms']
    s['bedroom_per_room'] = s['bedrooms'] / s['rooms']
    s['elder_per_room'] = s['hogar_mayor'] / s['rooms']
    s['adults_per_room'] = s['adult'] / s['rooms']
    s['child_per_room'] = s['hogar_nin'] / s['rooms']
    s['male_per_room'] = s['r4h3'] / s['rooms']
    s['female_per_room'] = s['r4m3'] / s['rooms']
    s['room_per_person_household'] = s['hhsize'] / s['rooms']
    s['rent_per_bedroom'] = s['v2a1'] / s['bedrooms']
    s['edler_per_bedroom'] = s['hogar_mayor'] / s['bedrooms']
    s['adults_per_bedroom'] = s['adult'] / s['bedrooms']
    s['child_per_bedroom'] = s['hogar_nin'] / s['bedrooms']
    s['male_per_bedroom'] = s['r4h3'] / s['bedrooms']
    s['female_per_bedroom'] = s['r4m3'] / s['bedrooms']
    s['bedrooms_per_person_household'] = s['hhsize'] / s['bedrooms']
    s['tablet_per_person_household'] = s['v18q1'] / s['hhsize']
    s['phone_per_person_household'] = s['qmobilephone'] / s['hhsize']
    s['age_12_19'] = s['hogar_nin'] - s['r4t1']
    return s


def _num_over_18(s: pd.DataFrame, adult_individual: pd.Series) -> pd.DataFrame:
    # Cell 102: a boolean Series of individuals selects heads by index label (see docstring).
    selected = adult_individual.reindex(s.index, fill_value=False)
    s['num_over_18'] = 0
    s['num_over_18'] = s[selected].groupby('idhogar').transform("count").iloc[:, 0]
    s['num_over_18'] = s.groupby("idhogar")["num_over_18"].transform("max")
    s['num_over_18'] = s['num_over_18'].fillna(0)
    return s


class AuthorFeatures(BaseEstimator, TransformerMixin):
    """Cells 11–110 over the training part and the holdout together, rows = heads."""

    def __init__(self, first_part: int = 0) -> None:
        self.first_part = first_part

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorFeatures":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        cut = self.first_part or len(X)
        data = X.reset_index(drop=True).copy()
        data[ROW] = np.r_[np.arange(cut), np.arange(len(data) - cut)]
        data = _clean(data)
        heads = _heads(data)
        position = heads.index.to_numpy()
        final = heads.merge(_individuals(data), on='idhogar', how='left')
        final.index = pd.RangeIndex(len(final))
        in_train = position < cut
        out = []
        for mask, part in ((in_train, data.iloc[:cut]), (~in_train, data.iloc[cut:])):
            s = final[mask].drop(columns=['Id'])
            s = _ratios(s)
            adults = (part['age'].reset_index(drop=True) >= 18)
            s = _num_over_18(s, adults)
            s = s.drop(columns='idhogar')
            s = s.replace([np.inf, -np.inf], np.nan)
            s = s.drop(NEEDLESS, axis=1)
            s = s.fillna(0)
            s.index = position[mask]
            out.append(s)
        return pd.concat(out)


class _Forest(RandomForestClassifier):
    def predict_proba(self, X: Any) -> np.ndarray:
        n_jobs, self.n_jobs = self.n_jobs, 1
        try:
            return super().predict_proba(X)
        finally:
            self.n_jobs = n_jobs


def _macro_f1(labels: np.ndarray, predictions: np.ndarray) -> tuple[str, float, bool]:
    predictions = np.asarray(predictions).T.reshape(len(np.unique(labels)), -1).argmax(axis=0)
    return 'macro_f1', f1_score(labels, predictions, average='macro'), True


def _learning_rate_power_0997(current_iter: int) -> float:
    lr = 0.1 * np.power(.995, current_iter)
    return max(lr, 0.02)


def _fold_models(features: np.ndarray, labels: np.ndarray, params: dict[str, Any], fold_seed: int,
                 decay: bool, random_state: int) -> list[lgb.LGBMClassifier]:
    models = []
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=fold_seed)
    for train_indices, valid_indices in folds.split(features, labels):
        model = lgb.LGBMClassifier(**params, objective='multiclass', n_jobs=N_JOBS, n_estimators=10000,
                                   random_state=random_state, verbose=-1)
        X_train, X_valid = features[train_indices], features[valid_indices]
        y_train, y_valid = labels[train_indices], labels[valid_indices]
        callbacks = [lgb.early_stopping(300, verbose=False)]
        if decay:
            callbacks.append(lgb.reset_parameter(learning_rate=_learning_rate_power_0997))
        model.fit(X_train, y_train, eval_metric=_macro_f1,
                  eval_set=[(X_train, y_train), (X_valid, y_valid)], eval_names=['train', 'valid'],
                  callbacks=callbacks)
        models.append(model)
    return models


def _fold_vote(models: list[lgb.LGBMClassifier], features: np.ndarray) -> np.ndarray:
    probabilities = pd.DataFrame(np.mean([m.predict_proba(features) for m in models], axis=0),
                                 columns=[1, 2, 3, 4])
    return probabilities.idxmax(axis=1).to_numpy()


class LightGBMVote(ClassifierMixin, BaseEstimator):
    """Cells 113–143: correlation filter, RFECV, four 5-fold LightGBM averages, row-wise mode."""

    def __init__(self, rfe_trees: int = 100, random_state: int = 0) -> None:
        self.rfe_trees = rfe_trees
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y: Any) -> "LightGBMVote":
        train_set = X.drop(columns=ROW).reset_index(drop=True)
        labels = np.asarray(y).astype(np.uint8)
        self.classes_ = np.unique(labels)
        corr_matrix = train_set.corr()
        upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
        self.to_drop_ = [column for column in upper.columns if any(abs(upper[column]) > 1)]
        train_set = train_set.drop(columns=self.to_drop_)
        self.features_ = list(train_set.columns)
        scorer = make_scorer(f1_score, greater_is_better=True, average='macro')
        estimator = _Forest(random_state=self.random_state, n_estimators=self.rfe_trees, n_jobs=N_JOBS)
        self.selector_ = RFECV(estimator, step=1, cv=3, scoring=scorer, n_jobs=1)
        self.selector_.fit(train_set, labels)
        train_selected = pd.DataFrame(self.selector_.transform(train_set),
                                      columns=train_set.columns[np.where(self.selector_.ranking_ == 1)[0]])
        full = np.array(train_set)
        self.s1_ = _fold_models(full, labels, HYP1, 103, True, self.random_state)
        self.s3_ = _fold_models(np.array(train_selected), labels, DEFAULT, 101, True, self.random_state)
        self.s4_ = _fold_models(full, labels, HYP3, 103, False, self.random_state)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        test_set = pd.DataFrame(X.drop(columns=ROW).reset_index(drop=True), columns=self.features_)
        test_selected = pd.DataFrame(self.selector_.transform(test_set),
                                     columns=test_set.columns[np.where(self.selector_.ranking_ == 1)[0]])
        full = np.array(test_set)
        s1 = _fold_vote(self.s1_, full)
        s3 = _fold_vote(self.s3_, np.array(test_selected))
        s4 = _fold_vote(self.s4_, full)
        rows = X[ROW].to_numpy()
        votes = np.column_stack([s1, s1, s4, s3, s4, rows])
        out = np.empty(len(X), dtype=int)
        for i, row in enumerate(votes):
            values, counts = np.unique(row, return_counts=True)
            out[i] = values[counts == counts.max()].min()
        return out


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    return Pipeline([("features", AuthorFeatures()), ("model", LightGBMVote())])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed, group=GROUP)
    train, held = frame.loc[~test], frame.loc[test]
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    if "features" in pipeline.named_steps:
        pipeline.set_params(features__first_part=len(train))
    prepare, model = pipeline[:-1], pipeline.steps[-1][1]
    features = prepare.fit_transform(pd.concat([train, held]).drop(columns=[TARGET]))
    fit_rows = features[features.index < len(train)]
    held_rows = features[features.index >= len(train)]
    y_fit = train[TARGET].to_numpy()[fit_rows.index.to_numpy()]
    model.fit(fit_rows, y_fit)
    predicted = model.predict(held_rows)
    held_positions = held_rows.index.to_numpy() - len(train)
    y_held = held[TARGET].to_numpy()[held_positions]
    metric = f1_score(y_held, predicted, average='macro')
    return RunResult(float(metric), held.index[held_positions].to_numpy(), predicted)
