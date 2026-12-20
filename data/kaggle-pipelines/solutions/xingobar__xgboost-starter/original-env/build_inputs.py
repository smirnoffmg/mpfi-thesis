"""E71 input of xingobar/xgboost-starter: the shared parts as the author's Kaggle files.

Usage: build_inputs.py WORKDIR
WORKDIR holds train_part.csv and test_part.csv (tools/parts.py). Writes there
gender_age_train.csv (device_id, gender, age, group — gender and age, training-only
columns the script drops at line 41, taken back from Kaggle's table) for the rows of the
training part, gender_age_test.csv (device_id) for the holdout, both in the parts' row
order, and links Kaggle's events and phone_brand_device_model tables, which the script
reads whole.
"""

import sys
from pathlib import Path

import pandas as pd

KAGGLE = Path.home() / "my/masters/dataset/kaggle_data/talkingdata-mobile-user-demographics/data"

work = Path(sys.argv[1])
train_ids = pd.read_csv(work / "train_part.csv", usecols=["device_id", "group"])
kaggle_train = pd.read_csv(KAGGLE / "gender_age_train.csv.zip")
train = train_ids[["device_id"]].merge(kaggle_train, on="device_id", how="left", validate="1:1")
assert train["group"].tolist() == train_ids["group"].tolist()
train[["device_id", "gender", "age", "group"]].to_csv(work / "gender_age_train.csv", index=False)
pd.read_csv(work / "test_part.csv", usecols=["device_id"]).to_csv(
    work / "gender_age_test.csv", index=False
)
for name in ("events.csv.zip", "phone_brand_device_model.csv.zip"):
    link = work / name
    if not link.exists():
        link.symlink_to(KAGGLE / name)
print(work, len(train))
