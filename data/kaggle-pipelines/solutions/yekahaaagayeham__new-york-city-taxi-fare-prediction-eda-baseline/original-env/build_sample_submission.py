"""Writes <dir>/sample_submission.csv for the holdout: the author's predict_and_submit (cell 112)
reads Kaggle's sample_submission.csv (key, fare_amount = 11.35 for every test row) and overwrites
fare_amount; here the keys are those of <dir>/test_part.csv, in its order."""

import sys
from pathlib import Path

import pandas as pd

work = Path(sys.argv[1])
keys = pd.read_csv(work / "test_part.csv", usecols=["key"])
keys.assign(fare_amount=11.35).to_csv(work / "sample_submission.csv", index=False)
print(work / "sample_submission.csv", len(keys))
