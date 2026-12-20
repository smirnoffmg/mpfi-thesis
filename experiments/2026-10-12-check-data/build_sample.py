"""dataset/kaggle_frame/sample.csv: the competitions that pass all inclusion conditions after E65."""
import csv
from pathlib import Path

FRAME = Path(__file__).resolve().parents[2] / "data/frame"
checks = {r["slug"]: r for r in csv.DictReader(open(FRAME / "data_checks.csv", encoding="utf-8"))}
verdicts = {r["slug"]: r for r in csv.DictReader(open(FRAME / "verdicts.csv", encoding="utf-8"))}


def outcome(c: dict[str, str]) -> str:
    if c["status"] != "ok":
        return f"status {c['status']}"
    if c["enough_rows"] != "True":
        return "condition 7"
    if c["trivial"] == "True":
        return "condition 6"
    if c["heterogeneous"] == "False":
        return "condition 3 (homogeneous)"
    if c["later_period"] == "True":
        return "condition 5 (later test period)"
    return ""


fields = ["slug", "manual_verdict", "task", "domain", "rows", "target", "tree_score", "data_verdict", "reason"]
rows = []
for slug, c in sorted(checks.items()):
    why = outcome(c)
    v = verdicts[slug]
    rows.append({"slug": slug, "manual_verdict": v["verdict"], "task": v["task"], "domain": v["domain"],
                 "rows": c["rows"], "target": c["target"], "tree_score": c["tree_score"],
                 "data_verdict": "exclude" if why else "include", "reason": why})
with (FRAME / "sample.csv").open("w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=fields)
    w.writeheader()
    w.writerows(rows)
print(sum(r["data_verdict"] == "include" for r in rows), "include of", len(rows))
for r in rows:
    if r["reason"]:
        print(r["slug"], r["reason"])
