"""E71 input: the author's dataset muonneutrino/new-york-city-census-data into <work>/census/.

Run with the masters/scripts env (kaggle_frame): uv run --project ~/my/masters/scripts python fetch_census.py <work>
"""

import sys
from pathlib import Path

from kaggle_frame import api

folder = Path(sys.argv[1]) / "census"
folder.mkdir(parents=True, exist_ok=True)
api.connect().dataset_download_files("muonneutrino/new-york-city-census-data", path=str(folder), unzip=True)
print(sorted(p.name for p in folder.iterdir()))
