"""Plan the 20 E72 pipelines into the E73 screening queue and work them on this Mac, cheapest first.

Usage: python3 -I run_local.py [plan|work] [--workers N] [--skip SLUG ...]
"""

import argparse
import csv
import os
import subprocess
from pathlib import Path

MASTERS = Path(__file__).resolve().parents[2]
QUEUE = MASTERS / "dataset/ces/screening/queue.db"
DRAWS = MASTERS / "experiments/2026-10-20-g-study-transfer/draws.csv"
# Seconds per run measured in E70/E71 and the smoke runs of 26.10; unmeasured ones go
# in the middle.
SLOW = {
    "misfyre__encoding-feature-comb-modkzs-1108-72665": 420,
    "arsenyinfo__easy-feature-selection-pipeline-0-55-at-lb": 180,
    "jagadeesh06__give-me-some-credit-eda-imputation-rf-xgb": 150,
    "mushtakovvv__notebooka2228eca7f": 97,
    "nehabhandari1__forest-prediction-final": 75,
}
ENV = dict(os.environ, CES_ADAPTERS=str(MASTERS / "data/kaggle-pipelines/solutions"))


def slugs() -> list[str]:
    rows = csv.DictReader(DRAWS.open())
    found = [r["ref"].replace("/", "__") for r in rows if r["status"] == "accepted"]
    return sorted(found, key=lambda s: SLOW.get(s, 30))


def ces(*args: str) -> int:
    cmd = ["uv", "run", "ces", *args, "--queue", str(QUEUE)]
    print("$", " ".join(cmd), flush=True)
    return subprocess.run(cmd, cwd=MASTERS / "scripts", env=ENV).returncode


if __name__ == "__main__":
    QUEUE.parent.mkdir(parents=True, exist_ok=True)
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["plan", "work"])
    parser.add_argument("--workers", default="2")
    parser.add_argument("--skip", nargs="*", default=["misfyre__encoding-feature-comb-modkzs-1108-72665"])
    args = parser.parse_args()
    extra = ["--seeds", "2", "--split", "fixed", "--catalog", "screening"] if args.stage == "plan" else ["--workers", args.workers]
    for slug in [s for s in slugs() if s not in set(args.skip)]:
        code = ces(args.stage, slug, *extra)
        if code:
            print(f"!! {slug}: exit {code}", flush=True)
