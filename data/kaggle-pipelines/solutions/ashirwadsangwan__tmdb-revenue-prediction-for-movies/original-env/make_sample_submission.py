"""E71: the author's sample_submission.csv for our holdout: its ids in test_part.csv order.

Usage: make_sample_submission.py WORKDIR (holds test_part.csv, gets sample_submission.csv)
"""

import sys
from pathlib import Path

import pandas as pd

work = Path(sys.argv[1])
ids = pd.read_csv(work / "test_part.csv", usecols=["id"])
ids.assign(revenue=1000000).to_csv(work / "sample_submission.csv", index=False)
print(work / "sample_submission.csv", len(ids))
