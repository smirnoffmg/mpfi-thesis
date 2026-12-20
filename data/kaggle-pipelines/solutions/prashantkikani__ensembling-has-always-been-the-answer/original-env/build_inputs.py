"""E71: the sample_submission.csv the script reads (line 199), built for the holdout.

Usage: build_inputs.py WORKDIR — WORKDIR holds test_part.csv (tools/parts.py); writes
WORKDIR/sample_submission.csv with the holdout's IDs in its row order and target 0, the
shape of the competition's sample submission.
"""

import sys
from pathlib import Path

import pandas as pd

work = Path(sys.argv[1])
ids = pd.read_csv(work / "test_part.csv", usecols=["ID"])
ids.assign(target=0).to_csv(work / "sample_submission.csv", index=False)
print(work / "sample_submission.csv", len(ids))
