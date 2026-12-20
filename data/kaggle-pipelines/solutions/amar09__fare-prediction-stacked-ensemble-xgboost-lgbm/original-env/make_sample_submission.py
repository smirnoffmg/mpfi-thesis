"""E71: sample_submission.csv for the holdout, in the order of test_part.csv.

Usage: make_sample_submission.py WORKDIR
Kaggle's sample_submission.csv lists the test keys with fare_amount 11.35; the author reads
it only to fill fare_amount with the predictions (cells 95-96).
"""

import sys
from pathlib import Path

import pandas as pd

work = Path(sys.argv[1])
keys = pd.read_csv(work / "test_part.csv", usecols=["key"])
keys.assign(fare_amount=11.35).to_csv(work / "sample_submission.csv", index=False)
print(work / "sample_submission.csv", len(keys))
