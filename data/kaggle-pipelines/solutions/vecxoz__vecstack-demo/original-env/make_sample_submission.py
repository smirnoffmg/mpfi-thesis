"""Write WORKDIR/sample_submission.csv for the holdout, as Kaggle's file: id and loss 0.

Usage: make_sample_submission.py WORKDIR (run after tools/parts.py)
"""

import sys
from pathlib import Path

import pandas as pd

work = Path(sys.argv[1])
ids = pd.read_csv(work / "test_part.csv", usecols=["id"])["id"]
pd.DataFrame({"id": ids, "loss": 0}).to_csv(work / "sample_submission.csv", index=False)
print(work / "sample_submission.csv", len(ids))
