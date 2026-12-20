"""E71: the competition's sample_submission for our holdout (test_part.csv).

Kaggle's file has one row per test row: ID counting from 1 and the five outcomes, with
Adoption 1 and the rest 0 as integers; the same layout is written for the holdout rows,
in the order of test_part.csv.
Usage: build_sample_submission.py WORKDIR  (reads WORKDIR/test_part.csv, writes WORKDIR/sample_submission.csv)
"""

import sys
from pathlib import Path

import pandas as pd

work = Path(sys.argv[1])
n = len(pd.read_csv(work / "test_part.csv"))
sample = pd.DataFrame({"ID": range(1, n + 1), "Adoption": 1, "Died": 0, "Euthanasia": 0,
                       "Return_to_owner": 0, "Transfer": 0})
sample.to_csv(work / "sample_submission.csv", index=False)
print(work / "sample_submission.csv", n)
