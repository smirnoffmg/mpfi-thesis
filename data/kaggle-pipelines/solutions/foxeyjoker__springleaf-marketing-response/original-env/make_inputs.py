"""Builds the author's sample_submission.csv for the holdout: ID in the order of test_part.csv, target 0.

Usage: make_inputs.py WORKDIR  (WORKDIR holds test_part.csv from tools/parts.py)
"""

import sys
from pathlib import Path

import pandas as pd

work = Path(sys.argv[1])
ids = pd.read_csv(work / "test_part.csv", usecols=["ID"])["ID"]
pd.DataFrame({"ID": ids, "target": 0}).to_csv(work / "sample_submission.csv", index=False)
print(work / "sample_submission.csv", len(ids))
