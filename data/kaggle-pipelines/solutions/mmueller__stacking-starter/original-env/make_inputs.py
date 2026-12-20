"""E71: the author's sample_submission.csv for the holdout: its ids in test_part.csv order, loss 0.0.

Usage: make_inputs.py WORKDIR (the directory tools/parts.py wrote).
The loss is written as a float so that pandas 3 lets the script put float predictions in it.
"""

import sys
from pathlib import Path

import pandas as pd

work = Path(sys.argv[1])
ids = pd.read_csv(work / "test_part.csv", usecols=["id"])["id"]
pd.DataFrame({"id": ids, "loss": 0.0}).to_csv(work / "sample_submission.csv", index=False)
print(work / "sample_submission.csv", len(ids))
