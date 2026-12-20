"""E71 inputs for the original, built from the files of tools/parts.py.

Usage: make_inputs.py WORKDIR KAGGLE_TRAIN_CSV
- train_part_subtype.csv: train_part.csv with OutcomeSubtype put back after OutcomeType,
  joined by AnimalID from the competition's train.csv.gz. The frame drops it as a
  train-only column (kaggle_frame TRAIN_ONLY); the notebook only drops it again (cell 13)
  and fails without it. It never reaches the model.
- sample_submission.csv: one row per holdout row, the columns of the competition's
  sample_submission.csv.gz (ID and the five classes in alphabetical order); the notebook
  overwrites every value but ID (cell 39).
"""

import sys
from pathlib import Path

import pandas as pd

CLASSES = ["Adoption", "Died", "Euthanasia", "Return_to_owner", "Transfer"]

work, kaggle_train = Path(sys.argv[1]), Path(sys.argv[2])
train = pd.read_csv(work / "train_part.csv")
subtype = pd.read_csv(kaggle_train, usecols=["AnimalID", "OutcomeSubtype"]).set_index("AnimalID")
assert subtype.index.is_unique and train["AnimalID"].isin(subtype.index).all()
train.insert(train.columns.get_loc("OutcomeType") + 1, "OutcomeSubtype",
             subtype.loc[train["AnimalID"], "OutcomeSubtype"].to_numpy())
train.to_csv(work / "train_part_subtype.csv", index=False)

n = len(pd.read_csv(work / "test_part.csv", usecols=["AnimalID"]))
sub = pd.DataFrame(0.0, index=range(n), columns=CLASSES)
sub.insert(0, "ID", range(1, n + 1))
sub.to_csv(work / "sample_submission.csv", index=False)
print(work, len(train), n)
