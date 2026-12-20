"""Builds the author's sample_submission for the holdout, shaped as Kaggle's: ID 1..n, Adoption 1, others 0.

Usage: make_sample_submission.py WORKDIR  (reads WORKDIR/test_part.csv, writes WORKDIR/sample_submission.csv)
"""

import sys
from pathlib import Path

import pandas as pd

work = Path(sys.argv[1])
n = len(pd.read_csv(work / "test_part.csv"))
pd.DataFrame(
    {"ID": range(1, n + 1), "Adoption": 1, "Died": 0, "Euthanasia": 0, "Return_to_owner": 0, "Transfer": 0}
).to_csv(work / "sample_submission.csv", index=False)
