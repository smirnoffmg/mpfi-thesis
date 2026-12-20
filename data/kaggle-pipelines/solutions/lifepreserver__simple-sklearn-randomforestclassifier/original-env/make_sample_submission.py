"""E71: the author reads ../input/sample_submission.csv; built here from the holdout's Ids, Response 8 as in Kaggle's file.

Usage: make_sample_submission.py WORK_DIR (holds test_part.csv; writes sample_submission.csv)
"""

import sys
from pathlib import Path

import pandas as pd

work = Path(sys.argv[1])
ids = pd.read_csv(work / "test_part.csv", usecols=["Id"])
ids.assign(Response=8).to_csv(work / "sample_submission.csv", index=False)
print(work / "sample_submission.csv", len(ids))
