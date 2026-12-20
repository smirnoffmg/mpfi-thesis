"""E71: the author's input files from tools/parts.py output.

Usage: build_inputs.py WORKDIR [TRAIN_ROWS]
train.csv.gz is the training part as written (with the training-only OutcomeSubtype);
test.csv.gz is the holdout in the shape of the Kaggle test: ID 1..n, no AnimalID and no
OutcomeSubtype; sample_submission.csv.gz has the Kaggle columns. TRAIN_ROWS takes a
stratified random slice of the training part (smoke and timing runs only).
"""

import sys
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

CLASSES = ["Adoption", "Died", "Euthanasia", "Return_to_owner", "Transfer"]

work = Path(sys.argv[1])
train = pd.read_csv(work / "train_part.csv")
if len(sys.argv) > 2:
    train, _ = train_test_split(train, train_size=int(sys.argv[2]), random_state=1,
                                stratify=train["OutcomeType"])
held = pd.read_csv(work / "test_part.csv")
test = held.drop(columns=["AnimalID", "OutcomeSubtype"])
test.insert(0, "ID", range(1, len(test) + 1))
sample = pd.DataFrame({"ID": test["ID"], **{c: int(c == "Adoption") for c in CLASSES}})
train.to_csv(work / "train.csv.gz", index=False)
test.to_csv(work / "test.csv.gz", index=False)
sample.to_csv(work / "sample_submission.csv.gz", index=False)
print(work, len(train), len(test))
