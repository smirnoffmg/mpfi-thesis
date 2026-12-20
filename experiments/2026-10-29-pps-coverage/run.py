import csv, json, os, subprocess, sys
from pathlib import Path
M = Path(__file__).resolve().parents[2]
SOL = M / "data/kaggle-pipelines/solutions"
here = Path(__file__).parent
rows = csv.DictReader((M / "experiments/2026-10-20-g-study-transfer/draws.csv").open())
slugs = [r["ref"].replace("/", "__") for r in rows if r["status"] == "accepted"]
slugs = [s for s in slugs if not s.startswith("misfyre")]
with open(here / "steps.jsonl", "w") as out:
    for slug in slugs:
        py = M / "ces/envs" / slug / "bin/python"
        r = subprocess.run([str(py), "-I", str(here / "steps.py"), slug, str(SOL)],
                           capture_output=True, text=True, cwd=here,
                           env=dict(os.environ, CES_ADAPTERS=str(SOL)))
        line = [l for l in r.stdout.splitlines() if l.startswith("{")]
        out.write((line[-1] if line else json.dumps({"slug": slug, "error": r.stderr[-300:]})) + "\n")
        print(slug, "ok" if line else "ERROR " + r.stderr[-200:].replace("\n", " "))
