"""Put the training-only column OutcomeSubtype back into train_part.csv for the original.

The shared frame drops it (12.10/12); the author's cell 32 drops it by name and fails
without it. Values come from the competition's train.csv.gz by AnimalID; nothing else changes.
Usage: add_subtype.py WORKDIR [KAGGLE_TRAIN]
"""

import sys
from pathlib import Path

import pandas as pd

work = Path(sys.argv[1])
raw = Path(sys.argv[2]) if len(sys.argv) > 2 else (
    Path.home() / "my/masters/dataset/kaggle_data/shelter-animal-outcomes/data/train.csv.gz")
part = pd.read_csv(work / "train_part.csv", dtype=str, keep_default_na=False)
subtype = pd.read_csv(raw, dtype=str, keep_default_na=False).set_index("AnimalID")["OutcomeSubtype"]
assert part["AnimalID"].isin(subtype.index).all()
part.insert(part.columns.get_loc("OutcomeType") + 1, "OutcomeSubtype",
            subtype.loc[part["AnimalID"]].to_numpy())
part.to_csv(work / "train_part.csv", index=False)
print(work / "train_part.csv", len(part), int((part["OutcomeSubtype"] == "").sum()), "empty subtypes")
