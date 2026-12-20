"""CES adapter: Kaggle kernel ar89dsl/genetic-algo-feature-selection-hyperparameters (E70, 05.11.2026).

santander-customer-satisfaction: whether a customer is unsatisfied. The notebook's
submitted model re-expressed as one scikit-learn estimator; the notebook itself is not
executed. Cell numbers are those of the .ipynb.

  var3     — -999999 in var3 replaced by 2 on the training rows only (cell 10); the
             author's test (here the holdout) keeps -999999.
  split    — the author's validation split: 20 %, stratified, random_state 1989 (cell 12).
             The submitted model is trained on the remaining 80 % only; the validation
             rows feed only printed scores.
  scale    — StandardScaler then MinMaxScaler on every column (cell 14), fitted on the
             80 % part; the holdout is scaled by a copy fitted on the holdout itself, as the
             author fits it again on test (`preprocessor_preds.fit_transform(df_test)`).
  search   — the author's genetic algorithm (cells 17–33, functions copied as written)
             over feature subsets and five XGBClassifier hyperparameters (cell 38):
             5 generations, population 20, 5 hyperparameter variants per candidate,
             crossover 0.8, mutation 0.02, increment 0.01, fitness = mean ROC AUC of
             cross_val_score(cv=5) on the 80 % part.
  model    — XGBClassifier(scale_pos_weight=25) with the hyperparameters of the first row
             holding the highest fitness, fitted on the 80 % part with its feature subset
             (cell 48); the score is its probability of the positive class (cell 52).

The search picks hyperparameters and columns of one fixed model (XGBClassifier), so it is
transferred inside fit as a hyperparameter search (02.11 g). Kept as written: the
crossover copies a parent's hyperparameter dict and mutates it in place, so stored
solutions change after they were scored (cells 19, 21); the remainder of each new
generation is repeated `population_remainder` times, not `hyperparams_multiple` (cell 23).
Seeds: the search is unseeded in the notebook (cell 35 says so); its global numpy state is
seeded with the run's model seed at the start of the search (01.11 a); xgboost's default
seed 0 is replaced by the run seed in the search and in the final model.
Compatibility (20.10/7): `np.int` → `int`, `DataFrame.append` → `pd.concat`,
`sklearn.utils.testing.ignore_warnings` → warnings filter (removed APIs).

Not carried over: data insight and health prints (cells 6, 8, 10's display), the ElasticNet
search and its validation predictions (cells 36, 48) — they never reach the submission
and, as the search is seeded at its start, do not change the XGBoost search; the plots
(cells 40–46); the validation scores (cell 49); the submission file (cell 52).

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
ROC AUC, predictions are labels at the training part's class share (20.10/5).

Data: the competition's training frame as check-data built it (E65), cached as
<data_dir>/frame.parquet on first load.
"""

import os
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import numpy.random as rnd
import pandas as pd
from scipy import spatial
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.compose import ColumnTransformer
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from xgboost import XGBClassifier

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "ar89dsl/genetic-algo-feature-selection-hyperparameters"
COMPETITION = "santander-customer-satisfaction"
TASK = "binary"
TARGET = "TARGET"
ID = "ID"
METRIC = "roc_auc"
MSS_COLUMNS = ("var15", "saldo_medio_var5_hace2", "saldo_medio_var5_ult1")  # 20.10/4
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))

XGB_HYPERPARAMS = {
    "names": ["learning_rate", "max_depth", "min_child_weight", "gamma", "colsample_bytree"],
    "min_value": [0.03, 2, 1, 0, 0.3],
    "max_value": [0.3, 15, 7, 0.5, 0.7],
    "type": ["float", "int", "int", "float", "float"],
}


# ---- cells 17–33, as written (compatibility only) ----

def f_random_candidates(features_name, population, hyperparams, output_type, df_pop=False):
    if output_type == "feature":
        feature_size = rnd.choice(a=range(10, 91), size=population, replace=True)
        feature_size = [np.round(pct / 100 * len(features_name)) for pct in feature_size]
        selection = [rnd.choice(a=range(0, len(features_name) - 1), replace=False,
                                size=cols.astype("int")) for cols in feature_size]
        selection = [list(selection[i]) for i in range(len(selection))]
        return selection
    elif (output_type == "hyperparams") & (hyperparams != False):  # noqa: E712
        random_hyperparams = []
        for j in range(len(hyperparams["names"])):
            temp = np.random.uniform(hyperparams["min_value"][j], hyperparams["max_value"][j],
                                     population)
            random_hyperparams.append(temp)
        n_features = df_pop["features"].apply(len).tolist()
        hyperparam_vals = []
        for i in range(population):
            val: dict[str, list[Any]] = {"name": [], "value": []}
            for j in range(len(hyperparams["names"])):
                val["name"].append(hyperparams["names"][j])
                temp = random_hyperparams[j][i]
                if hyperparams["type"][j] == "int":
                    temp = np.int64(round(temp))
                if hyperparams["names"][j] == "max_features":
                    temp = min(temp, n_features[i])
                val["value"].append(temp)
            hyperparam_vals.append(val)
            del val
        return hyperparam_vals


def f_gen_child_crossover(df, features_name, hyperparams, output_type):
    if output_type == "feature":
        l_features = list(range(0, len(features_name)))
        cross_point = int(rnd.randint(low=0, high=len(features_name), size=1)[0])
        selection = np.random.choice(df.features, size=2, replace=False, p=df.probability)
        par1 = list(selection[0])
        par2 = list(selection[1])
        par1 = [item in par1 for item in l_features]
        par2 = [item in par2 for item in l_features]
        child = par1[0:cross_point] + par2[cross_point:]
        child = [i for i, x in enumerate(child) if x == True]  # noqa: E712
        return child
    elif (output_type == "hyperparams") & (hyperparams != False):  # noqa: E712
        n_hyperparameters = len(hyperparams["min_value"])
        selection = np.random.choice(df.hyperparameters, size=n_hyperparameters, replace=False,
                                     p=df.probability)
        parent_choice = list(np.random.choice(range(n_hyperparameters), size=n_hyperparameters,
                                              replace=False))
        child = selection[0]
        for i in range(n_hyperparameters):
            child["value"][i] = selection[parent_choice[i]]["value"][i]
        return child


def f_gen_child_mutate(candidate, features_name, p_mutate, hyperparams, output_type,
                       hyperparams_increment):
    if output_type == "feature":
        l_features = list(range(0, len(features_name)))
        candidate = [item in candidate for item in l_features]
        candidate_new = []
        for item in candidate:
            if rnd.rand() <= p_mutate:
                candidate_new.append(not item)
            else:
                candidate_new.append(item)
        candidate_new = [i for i, x in enumerate(candidate_new) if x == True]  # noqa: E712
        return candidate_new
    elif (output_type == "hyperparams") & (hyperparams != False):  # noqa: E712
        v_mutate = (np.random.uniform((1 - hyperparams_increment), (1 + hyperparams_increment),
                                      1)).item()
        l_min = hyperparams["min_value"]
        l_max = hyperparams["max_value"]
        n_hyperparameters = len(l_min)
        candidate_new = []
        for i in range(n_hyperparameters):
            if rnd.rand() <= p_mutate:
                temp = candidate["value"][i] * v_mutate
                if hyperparams["type"][i] == "int":
                    temp = np.int64(round(temp))
                candidate_new.append(temp)
            else:
                candidate_new.append(candidate["value"][i])
        for i in range(n_hyperparameters):
            if candidate_new[i] < l_min[i]:
                candidate_new[i] = l_min[i]
            elif candidate_new[i] > l_max[i]:
                candidate_new[i] = l_max[i]
        candidate["value"] = candidate_new
        return candidate


def f_generate_population(inital_flag, population, features_name, p_crossover, p_mutate,
                          hyperparams, hyperparams_increment, hyperparams_multiple,
                          df=False, generation=0, initalise=False):
    if inital_flag == True:  # noqa: E712
        if initalise != False:  # noqa: E712
            population = population - 1
        df_pop = pd.DataFrame({"generation": generation,
                               "candidate": range(0, population),
                               "features": f_random_candidates(features_name, population,
                                                               hyperparams,
                                                               output_type="feature")})
        df_pop = df_pop.loc[df_pop.index.repeat(hyperparams_multiple)]
        df_pop["hyperparameters"] = f_random_candidates(
            features_name=features_name, population=population * hyperparams_multiple,
            hyperparams=hyperparams, output_type="hyperparams", df_pop=df_pop)
        if initalise != False:  # noqa: E712
            df = pd.DataFrame({"generation": generation,
                               "candidate": range(population, population + 1),
                               "features": [initalise["features"]],
                               "hyperparameters": [initalise["hyperparameters"]]},
                              index=[population])
            df_pop = pd.concat([df_pop, df])
        df_pop.index = range(0, population * hyperparams_multiple)
        return df_pop
    else:
        population_crossover = round(population * p_crossover)
        population_remainder = population - population_crossover
        df_pop = pd.DataFrame({"generation": generation,
                               "candidate": range(0, population_crossover)})
        df_pop["features"] = [f_gen_child_crossover(df=df, features_name=features_name,
                                                    hyperparams=hyperparams,
                                                    output_type="feature")
                              for _ in range(population_crossover)]
        df_pop = df_pop.loc[df_pop.index.repeat(hyperparams_multiple)]
        df_pop["hyperparameters"] = [f_gen_child_crossover(df=df, features_name=features_name,
                                                           hyperparams=hyperparams,
                                                           output_type="hyperparams")
                                     for _ in range(population_crossover * hyperparams_multiple)]
        df_pop.index = range(0, population_crossover * hyperparams_multiple)
        df_temp = pd.DataFrame({"generation": generation,
                                "candidate": range(population_crossover, population)})
        selected_index = df.sample(n=population_remainder, replace=False,
                                   weights=df.probability).candidate.tolist()
        selected_features = df.iloc[selected_index, :].features.tolist()
        selected_params = df.iloc[selected_index, :].hyperparameters.tolist()
        df_temp["features"] = [selected_features[i] for i in range(len(selected_features))]
        df_temp["hyperparameters"] = [selected_params[i] for i in range(len(selected_params))]
        df_temp = df_temp.loc[df_temp.index.repeat(population_remainder)]
        df_pop = pd.concat([df_pop, df_temp], ignore_index=True)
        del selected_features, selected_params, df_temp
        df_pop["features"] = df_pop.features.apply(
            f_gen_child_mutate, features_name=features_name, p_mutate=p_mutate,
            hyperparams=hyperparams, output_type="feature",
            hyperparams_increment=hyperparams_increment)
        df_pop["hyperparameters"] = df_pop.hyperparameters.apply(
            f_gen_child_mutate, features_name=features_name, p_mutate=p_mutate,
            hyperparams=hyperparams, output_type="hyperparams",
            hyperparams_increment=hyperparams_increment)
        if hyperparams != False:  # noqa: E712
            n_features = df_pop["features"].apply(len).tolist()
            for i in range(population):
                for j in range(len(hyperparams["names"])):
                    if hyperparams["names"][j] == "max_features":
                        if df_pop.hyperparameters[i]["value"][j] > n_features[i]:
                            df_pop.hyperparameters[i]["value"][j] = n_features[i]
        return df_pop


def f_fitness(model, eval_metric, features, target, feature_idx, kfold, hyperparams):
    n_hyperparams = len(hyperparams["name"])
    hyperparameters = {hyperparams["name"][0]: hyperparams["value"][0]}
    if n_hyperparams > 1:
        for i in range(n_hyperparams):
            tempparameters = {hyperparams["name"][i]: hyperparams["value"][i]}
            hyperparameters = {**hyperparameters, **tempparameters}
    if kfold == False:  # noqa: E712
        kfold = 5
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        results = cross_val_score(model.set_params(**hyperparameters),
                                  features.iloc[:, feature_idx], target, cv=kfold,
                                  scoring=eval_metric)
    results[np.isnan(results)] = 0
    return results


def f_evaluation_score(df, features, target, eval_metric, model, kfold, hyperparams):
    evaluation_score = []
    for val in range(0, len(df)):
        eval_score = f_fitness(model=model, eval_metric=eval_metric, features=features,
                               target=target, feature_idx=df["features"][val], kfold=kfold,
                               hyperparams=df["hyperparameters"][val])
        evaluation_score.append(eval_score.mean())
    return evaluation_score


def f_j_sim(list1, list2):
    s1 = set(list1)
    s2 = set(list2)
    return float(len(s1.intersection(s2)) / len(s1.union(s2)))


def f_c_sim(l_other, l_best_score):
    return 1 - spatial.distance.cosine(l_best_score, l_other["value"])


def f_sim_n_prob(df):
    l_best_score = df.features[df["fitness_score"].idxmax()]
    df["similarity_features"] = df["features"].apply(f_j_sim, list2=l_best_score)
    l_best_score = df.hyperparameters[df["fitness_score"].idxmax()]["value"]
    df["similarity_hyperparameters"] = df.hyperparameters.apply(f_c_sim,
                                                                l_best_score=l_best_score)
    df["probability"] = df["fitness_score"] / sum(df["fitness_score"])
    return df


def f_population_features(df, features, target, desiriability, eval_metric, model, kfold,
                          hyperparams):
    df["feature_size"] = df["features"].apply(len)
    df["evaluation_score"] = f_evaluation_score(df, features, target, eval_metric, model, kfold,
                                                hyperparams)
    # desiriability is False in the call of cell 38
    df["fitness_score"] = df["evaluation_score"]
    return df


def f_model_optimisation(df, target_var, generations, population, eval_metric, model,
                         kfold=False, hyperparams_multiple=3, hyperparams=False,
                         desiriability=False, p_crossover=0.8, p_mutate=0.01,
                         hyperparams_increment=0.1, elitism=False, gens_no_improve=False,
                         initalise=False):
    features = df.drop(target_var, axis=1)
    features_name = features.columns
    target = df[target_var]
    df_pop_cur = f_generate_population(
        inital_flag=True, population=population, features_name=features_name,
        p_crossover=p_crossover, p_mutate=p_mutate, hyperparams=hyperparams,
        hyperparams_increment=hyperparams_increment, hyperparams_multiple=hyperparams_multiple,
        initalise=initalise)
    df_pop_cur = f_population_features(df=df_pop_cur, features=features, target=target,
                                       desiriability=desiriability, eval_metric=eval_metric,
                                       model=model, kfold=kfold, hyperparams=hyperparams)
    df_pop_cur = df_pop_cur.loc[
        df_pop_cur.reset_index().groupby(["candidate"])["fitness_score"].idxmax()]
    df_pop_cur = f_sim_n_prob(df_pop_cur)
    df_output = df_pop_cur.copy()
    print("Gen: 00 - Global Best:" + str(round(df_output.fitness_score.max(), 4)), flush=True)
    for gen in range(1, generations):
        df_pop_cur = f_generate_population(
            inital_flag=False, generation=gen, population=(population - elitism),
            features_name=features_name, df=df_pop_cur, p_crossover=p_crossover,
            p_mutate=p_mutate, hyperparams=hyperparams,
            hyperparams_increment=hyperparams_increment,
            hyperparams_multiple=hyperparams_multiple)
        df_pop_cur = f_population_features(df=df_pop_cur, features=features, target=target,
                                           desiriability=desiriability,
                                           eval_metric=eval_metric, model=model, kfold=kfold,
                                           hyperparams=hyperparams)
        df_pop_cur = df_pop_cur.loc[
            df_pop_cur.reset_index().groupby(["candidate"])["fitness_score"].idxmax()]
        df_pop_cur = f_sim_n_prob(df=df_pop_cur)
        df_output = pd.concat([df_output, df_pop_cur], ignore_index=True)
        print("Gen: " + str(gen).zfill(2) + " - Global Best:"
              + str(round(df_output.fitness_score.max(), 4)), flush=True)
    return df_output


# ---- the submitted model ----

def _scaler(columns: Any) -> ColumnTransformer:
    trans_num = Pipeline(steps=[("Standarise", StandardScaler()), ("MinMax", MinMaxScaler())])
    return ColumnTransformer(transformers=[("num", trans_num, columns)])


class GeneticXGB(BaseEstimator, ClassifierMixin):
    """Cells 10–14, 38 and 48: the search and the final XGBClassifier on the 80 % part."""

    def __init__(self, random_state: int = 0, n_jobs: int = 1) -> None:
        self.random_state = random_state
        self.n_jobs = n_jobs

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "GeneticXGB":
        df_train = X.assign(**{TARGET: np.asarray(y)})
        df_train["var3"] = df_train["var3"].replace(-999999, 2)
        df_train, _ = train_test_split(df_train, test_size=0.2, random_state=1989,
                                       stratify=df_train.TARGET, shuffle=True)
        fts_num = df_train.drop(columns=[TARGET]).select_dtypes(np.number).columns
        scaled = pd.DataFrame(_scaler(fts_num).fit_transform(df_train))
        scaled.columns = fts_num
        df_train = pd.concat(
            [scaled, df_train.drop(columns=fts_num).reset_index(drop=True)], axis=1)
        self.columns_ = fts_num

        np.random.seed(self.random_state)
        search = f_model_optimisation(
            df=df_train, target_var=TARGET, generations=5, population=20, p_crossover=0.8,
            p_mutate=0.02, hyperparams_increment=0.01, hyperparams_multiple=5,
            eval_metric="roc_auc", kfold=False,
            model=XGBClassifier(objective="binary:logistic", scale_pos_weight=25,
                                random_state=self.random_state, n_jobs=self.n_jobs),
            hyperparams=XGB_HYPERPARAMS)
        best = search[search.fitness_score == max(search.fitness_score)]
        self.features_ = best.features.tolist()[0]
        chosen = best.hyperparameters.tolist()[0]
        params = {chosen["name"][0]: chosen["value"][0]}
        for i in range(len(chosen["name"])):
            params = {**params, chosen["name"][i]: chosen["value"][i]}
        self.model_ = XGBClassifier(scale_pos_weight=25, random_state=self.random_state,
                                    n_jobs=self.n_jobs)
        self.model_.set_params(**params)
        self.model_.fit(df_train.iloc[:, self.features_], df_train.TARGET)
        self.classes_ = self.model_.classes_
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        scaled = pd.DataFrame(_scaler(self.columns_).fit_transform(X[self.columns_]))
        scaled.columns = self.columns_
        return self.model_.predict_proba(scaled.iloc[:, self.features_])


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    return Pipeline([("model", GeneticXGB(n_jobs=N_JOBS))])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    features = frame.drop(columns=[TARGET, ID])
    pipeline.fit(features.loc[~test], frame.loc[~test, TARGET])
    probabilities = pipeline.predict_proba(features.loc[test])[:, 1]
    metric = roc_auc_score(frame.loc[test, TARGET], probabilities)
    share = float(frame.loc[~test, TARGET].mean())
    labels = kaggle.labels_at_share(probabilities, share)
    return RunResult(float(metric), frame.index[test].to_numpy(), labels)
