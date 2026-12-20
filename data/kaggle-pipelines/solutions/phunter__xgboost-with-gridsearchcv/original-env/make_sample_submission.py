"""Author input for E71: sample_submission.csv for the holdout (QuoteNumber of test_part.csv, flag 0).

Usage: make_sample_submission.py WORKDIR  (reads WORKDIR/test_part.csv, writes WORKDIR/sample_submission.csv)
"""

import sys
from pathlib import Path

import pandas as pd

work = Path(sys.argv[1])
test = pd.read_csv(work / "test_part.csv", usecols=["QuoteNumber"])
test.assign(QuoteConversion_Flag=0).to_csv(work / "sample_submission.csv", index=False)
print(work / "sample_submission.csv", len(test))
