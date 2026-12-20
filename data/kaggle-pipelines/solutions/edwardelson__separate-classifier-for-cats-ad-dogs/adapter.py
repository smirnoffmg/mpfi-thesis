"""CES adapter: Kaggle kernel edwardelson/separate-classifier-for-cats-ad-dogs (E70).

shelter-animal-outcomes: the outcome of an animal leaving the Austin shelter (five
classes). The notebook's model re-expressed as a scikit-learn Pipeline; the notebook is
not executed. Cell numbers are those of separate-classifier-for-cats-ad-dogs.ipynb.

  split    — dogs and cats get a model each (cell 2): rows with AnimalType "Dog" go to
             one, "Cat" to the other; AnimalType itself is dropped. The two predictions
             are put back in the order of the rows (cell 17 sorts them back by ID).
  features — the author's pre_processing (cell 6), per animal and per table as written:
             AnimalID dropped; Year, Month, Day, Hour, Minute of DateTime; SexuponOutcome
             filled with "Spayed Female" and turned into Virginity (unknown 0, neutered or
             spayed 1, intact 2) and Sex (unknown 0, male 1, female 2); has_name from
             Name; AgeuponOutcome filled with "1 month" and turned into days (month 30,
             year 365); Hairgroup from Breed (shorthair 0, longhair 1, other 2); for dogs
             only Aggresiveness, Allergic and Weight — breed lists typed in by the author
             from outside knowledge (markdown cell 5); Breed turned into mix 0 / not mix 1
             by its last word; Color cut to its first word and coded with
             pd.factorize(sort=True). The author factorizes the training table and the
             table he predicts each on its own (cell 6), so the codes of a colour can
             differ between them; kept: the step factorizes whatever table it is given.
             Columns in the author's order.
  model    — GradientBoostingClassifier() with the library defaults for each animal,
             fitted on all its training rows (cells 14–16; the same object is refitted,
             so the two fits are independent).

Not transferred: the plots (cells 4, 8, 15–16 feature importance), the commented-out
PCA (cell 10) and other classifiers (cell 14), the 70/30 validation split and its printed
accuracy and log loss (cells 12, 14: the final models are refitted on all rows), the
submission file (cell 17). The author's columns of probabilities are written by position
(Adoption, Died, Euthanasia, Return_to_owner, Transfer), which is the sorted order of
classes_ when both animals have all five classes, as they do in our training part.
The OutcomeSubtype column the author drops is not in the frame (train only, 12.10/12).

The author sets no seed for the boosting (its tree splitter permutes features); here the
run's model seed is given to both models. Old pandas filled gaps with
`df[col].fillna(..., inplace=True)`; that is done by assignment here.

Evaluation (20.10/2): the competition's shared holdout (`ces_runner.kaggle`), metric
multiclass log loss (the competition's); predictions are the most probable classes.
"""

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin, clone
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import log_loss
from sklearn.pipeline import Pipeline

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "edwardelson/separate-classifier-for-cats-ad-dogs"
COMPETITION = "shelter-animal-outcomes"
TASK = "multiclass"
TARGET = "OutcomeType"
METRIC = "mlogloss"
MSS_COLUMNS = ("DateTime", "Name", "SexuponOutcome")  # 20.10/4
SPLIT_SEED = kaggle.SPLIT_SEED


def _intact_group(sex: Any) -> int:
    try:
        intact_type = sex.split()
    except Exception:
        return 0
    if intact_type[0] == "Neutered" or intact_type[0] == "Spayed":
        return 1
    elif intact_type[0] == "Intact":
        return 2
    else:
        return 0


def _sex_group(sexs: Any) -> int:
    try:
        sex_type = sexs.split()
    except Exception:
        return 0
    if sex_type[0] == "Unknown":
        return 0
    elif sex_type[1] == "Male":
        return 1
    elif sex_type[1] == "Female":
        return 2
    else:
        return 0


def _check_has_name(name: Any) -> int:
    return 1 if type(name) is str else 0


def _age_group(age: Any) -> int | None:
    try:
        age_list = age.split()
    except Exception:
        return None
    ages = int(age_list[0])
    if age_list[1].find("s"):
        age_list[1] = age_list[1].replace("s", "")
    if age_list[1] == "day":
        return ages
    elif age_list[1] == "week":
        return ages * 7
    elif age_list[1] == "month":
        return ages * 30
    elif age_list[1] == "year":
        return ages * 365
    return None


def _hair_group(breed: str) -> int:
    if breed.find("Shorthair") != -1:
        return 0
    elif breed.find("Longhair") != -1:
        return 1
    else:
        return 2


def _first_match(breed: str, table: tuple[tuple[str, int], ...], other: int) -> int:
    for word, value in table:
        if breed.find(word) != -1:
            return value
    return other


AGGRESSIVE = (("Pit Bull", 1), ("Rottweiler", 2), ("Husky", 3), ("Shepherd", 4), ("Malamute", 5),
              ("Doberman", 6), ("Chow", 7), ("Dane", 8), ("Boxer", 9), ("Akita", 10))
ALLERGIC = (("Akita", 1), ("Malamute", 2), ("Eskimo", 3), ("Corgi", 4), ("Chow", 5), ("Shepherd", 6),
            ("Pyrenees", 7), ("Labrador", 8), ("Retriever", 9), ("Husky", 10))
WEIGHT = (("Pit Bull", 1), ("Husky", 1), ("Doberman", 1), ("Boxer", 1), ("Akita", 1), ("Chow", 1),
          ("Rottweiler", 2), ("Shepherd", 2), ("Malamute", 2), ("Dane", 2))


def _breed_group(breed_input: Any) -> int:
    breed = str(breed_input)
    if (' ' in breed) is False:
        br = breed
    else:
        breed_list = breed.split()
        try:
            br = breed_list[2]
        except IndexError:
            br = breed_list[1]
    return 0 if br == "Mix" else 1


def _color_group(color: Any) -> str:
    try:
        color_type = color.split()
    except Exception:
        return "unknown"
    return str(color_type[0])


class AuthorFeatures(BaseEstimator, TransformerMixin):
    """Cell 6, pre_processing, on one animal's table; Color is coded within the table given."""

    def __init__(self, animal_type: str = "Dog") -> None:
        self.animal_type = animal_type

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorFeatures":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.reset_index(drop=True)
        time = pd.to_datetime(df["DateTime"])
        sex = df["SexuponOutcome"].fillna("Spayed Female")
        age = df["AgeuponOutcome"].fillna("1 month")
        out = pd.DataFrame({
            "AgeuponOutcome": age.apply(_age_group),
            "Breed": df["Breed"].apply(_breed_group),
            "Color": pd.factorize(df["Color"].apply(_color_group), sort=True)[0],
            "Year": time.dt.year,
            "Month": time.dt.month,
            "Day": time.dt.day,
            "Hour": time.dt.hour,
            "Minute": time.dt.minute,
            "Virginity": sex.apply(_intact_group),
            "Sex": sex.apply(_sex_group),
            "has_name": df["Name"].apply(_check_has_name),
            "Hairgroup": df["Breed"].apply(_hair_group),
        })
        if self.animal_type == "Dog":
            out["Aggresiveness"] = df["Breed"].apply(lambda b: _first_match(b, AGGRESSIVE, 11))
            out["Allergic"] = df["Breed"].apply(lambda b: _first_match(b, ALLERGIC, 11))
            out["Weight"] = df["Breed"].apply(lambda b: _first_match(b, WEIGHT, 3))
        return out


class PerAnimal(ClassifierMixin, BaseEstimator):
    """Cells 2 and 15–17: a model for dogs and one for cats, predictions back in row order."""

    def __init__(self, dog: Any = None, cat: Any = None) -> None:
        self.dog = dog
        self.cat = cat

    def _masks(self, X: pd.DataFrame) -> dict[str, np.ndarray]:
        kind = X["AnimalType"].to_numpy()
        masks = {"Dog": kind == "Dog", "Cat": kind == "Cat"}
        if not (masks["Dog"] | masks["Cat"]).all():
            # the author keeps only these two, and his submission then has too few rows
            raise ValueError("AnimalType other than Dog or Cat")
        return masks

    def fit(self, X: pd.DataFrame, y: Any) -> "PerAnimal":
        y = np.asarray(y)
        masks = self._masks(X)
        self.models_ = {}
        for animal, model in (("Dog", self.dog), ("Cat", self.cat)):
            fitted = clone(model)
            fitted.fit(X.loc[masks[animal]].drop(columns=["AnimalType"]), y[masks[animal]])
            self.models_[animal] = fitted
        self.classes_ = self.models_["Dog"].classes_
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        masks = self._masks(X)
        out = np.zeros((len(X), len(self.classes_)))
        for animal, fitted in self.models_.items():
            if masks[animal].any():
                out[masks[animal]] = fitted.predict_proba(X.loc[masks[animal]].drop(columns=["AnimalType"]))
        return out

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.classes_[self.predict_proba(X).argmax(axis=1)]


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def _animal_model(animal_type: str) -> Pipeline:
    return Pipeline([("features", AuthorFeatures(animal_type)),
                     ("model", GradientBoostingClassifier())])


def build_pipeline() -> Pipeline:
    return Pipeline([("model", PerAnimal(dog=_animal_model("Dog"), cat=_animal_model("Cat")))])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed)
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    features = frame.drop(columns=[TARGET])
    pipeline.fit(features.loc[~test], frame.loc[~test, TARGET])
    probabilities = pipeline.predict_proba(features.loc[test])
    classes = pipeline.classes_
    metric = log_loss(frame.loc[test, TARGET], probabilities, labels=classes)
    return RunResult(
        float(metric), frame.index[test].to_numpy(), classes[probabilities.argmax(axis=1)]
    )
