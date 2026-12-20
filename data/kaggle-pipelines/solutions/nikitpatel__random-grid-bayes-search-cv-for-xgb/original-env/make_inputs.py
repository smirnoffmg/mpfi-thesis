"""E71: the author's sample_submission.csv for the holdout: its Ids in the order of test_part.csv.

Usage: make_inputs.py WORKDIR (the folder parts.py wrote)
"""

import sys
from pathlib import Path

import pandas as pd

work = Path(sys.argv[1])
ids = pd.read_csv(work / "test_part.csv", usecols=["Id"])["Id"]
pd.DataFrame({"Id": ids, "Target": 4}).to_csv(work / "sample_submission.csv", index=False)
print(work / "sample_submission.csv", len(ids))
