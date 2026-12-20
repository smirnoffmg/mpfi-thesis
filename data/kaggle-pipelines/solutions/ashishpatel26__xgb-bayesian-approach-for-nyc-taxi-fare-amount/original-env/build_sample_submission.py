"""E71: the competition's sample_submission.csv for the holdout: its keys, the sample's constant fare 11.35.

Usage: build_sample_submission.py WORKDIR  (reads WORKDIR/test_part.csv, writes WORKDIR/sample_submission.csv)
"""

import sys
from pathlib import Path

import pandas as pd

work = Path(sys.argv[1])
keys = pd.read_csv(work / "test_part.csv", usecols=["key"])["key"]
pd.DataFrame({"key": keys, "fare_amount": 11.35}).to_csv(work / "sample_submission.csv", index=False)
print(work / "sample_submission.csv", len(keys))
