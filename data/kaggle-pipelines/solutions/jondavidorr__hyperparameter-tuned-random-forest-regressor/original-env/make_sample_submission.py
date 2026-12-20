"""Writes <dir>/sample_submission.csv for the holdout: the ID column of test_part.csv and target 0,
the shape of Kaggle's sample_submission.csv (ID,target), which cells 46 and 59 read."""
import sys
from pathlib import Path
import pandas as pd
work = Path(sys.argv[1])
ids = pd.read_csv(work / "test_part.csv", usecols=["ID"])
ids.assign(target=0).to_csv(work / "sample_submission.csv", index=False)
print(work / "sample_submission.csv", len(ids))
