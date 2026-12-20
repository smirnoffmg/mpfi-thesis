"""E71: the author's input files from tools/parts.py output.

Usage: build_inputs.py WORKDIR KAGGLE_TRAIN_CSV_GZ
Writes WORKDIR/train.csv, test.csv and sample_submission.csv in the shape of the Kaggle
files. train.csv takes back the training-only OutcomeSubtype by AnimalID (cell 20
drops it and fails without it), test.csv names AnimalID as ID, as the Kaggle test
does, and sample_submission.csv lists the holdout in order with the five class columns.
Text is copied as written (no parsing of missing values).
"""

import sys
from pathlib import Path

import pandas as pd

work, kaggle_train = Path(sys.argv[1]), Path(sys.argv[2])
text = {"dtype": str, "keep_default_na": False}
train = pd.read_csv(work / "train_part.csv", **text)
subtype = pd.read_csv(kaggle_train, usecols=["AnimalID", "OutcomeSubtype"], **text)
assert subtype["AnimalID"].is_unique
train.insert(
    train.columns.get_loc("OutcomeType") + 1,
    "OutcomeSubtype",
    train["AnimalID"].map(subtype.set_index("AnimalID")["OutcomeSubtype"]),
)
assert train["OutcomeSubtype"].notna().all()
train.to_csv(work / "train.csv", index=False)
test = pd.read_csv(work / "test_part.csv", **text).rename(columns={"AnimalID": "ID"})
test.to_csv(work / "test.csv", index=False)
classes = ["Adoption", "Died", "Euthanasia", "Return_to_owner", "Transfer"]
sub = pd.DataFrame({"ID": test["ID"], **{c: 0 for c in classes}})
sub.to_csv(work / "sample_submission.csv", index=False)
print(len(train), len(test))
