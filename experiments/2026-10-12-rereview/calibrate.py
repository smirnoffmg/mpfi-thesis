"""E63: compare the re-review verdicts with the control set labels (written before the re-review)."""
import csv, re
from pathlib import Path

HERE = Path(__file__).parent
NOTE = HERE / "Контрольный набор отбора Kaggle.md"
REASON_COND = {"non_tabular": "3", "task": "4", "not_iid": "5", "synthetic": "8", "duplicate": "9",
               "undocumented": "10", "leak": "11", "data_use": "13", "": ""}

control = []
for line in NOTE.read_text(encoding="utf-8").splitlines():
    m = re.match(r"\| \[([^\]]+)\]\([^)]+\) \| (включить|исключить) \| ([^|]+) \|", line)
    if m:
        control.append((m.group(1), m.group(2), m.group(3).strip()))
verdicts = {}
for p in sorted((HERE / "batches").glob("verdicts_*.csv")):
    for r in csv.DictReader(open(p, encoding="utf-8")):
        verdicts[r["slug"]] = r
for x in csv.DictReader(open(HERE / "consistency.csv", encoding="utf-8")):
    verdicts[x["slug"]] = {**verdicts[x["slug"]], "verdict": x["verdict"], "reason": x["reason"]}
p1_ok = p2_ok = True
rows = []
for slug, label, cond in control:
    v = verdicts.get(slug)
    if v is None:
        rows.append((slug, label, cond, "нет вердикта", "")); p1_ok = p2_ok = False; continue
    got = {"include": "включить", "exclude": "исключить", "unclear": "неясно"}[v["verdict"]]
    got_cond = REASON_COND[v["reason"]]
    if label == "включить":
        ok = got == "включить"; p1_ok &= ok
    else:
        ok = got == "исключить" and got_cond == cond
        if got != "исключить": p2_ok = False
        elif got_cond != cond: ok = "разобрать"
    rows.append((slug, label, cond, f"{got} {got_cond}".strip(), ok))
for r in rows:
    print(" | ".join(map(str, r)))
print("П1", "выполнено" if p1_ok else "НАРУШЕНО", "; П2", "выполнено" if p2_ok else "НАРУШЕНО (есть «включить» или «неясно» у отсекаемых)")
