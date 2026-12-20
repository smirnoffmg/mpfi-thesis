"""Write dataset/kaggle_frame/verdicts.csv from the accepted 12.10 verdicts (E64 + consistency pass)."""
import csv
from pathlib import Path

HERE = Path(__file__).parent
OUT = Path(__file__).resolve().parents[2] / "data/frame/verdicts.csv"
verdicts = {}
for p in sorted((HERE / "batches").glob("verdicts_*.csv")):
    for v in csv.DictReader(open(p, encoding="utf-8")):
        verdicts[v["slug"]] = v
for c in csv.DictReader(open(HERE / "consistency.csv", encoding="utf-8")):
    verdicts[c["slug"]] = {**verdicts[c["slug"]], "verdict": c["verdict"], "reason": c["reason"]}
fields = ["slug", "verdict", "reason", "task", "domain", "data_use"]
with OUT.open("w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=fields)
    w.writeheader()
    w.writerows({k: v[k] for k in fields} for v in sorted(verdicts.values(), key=lambda v: v["slug"]))
print(OUT, len(verdicts))
