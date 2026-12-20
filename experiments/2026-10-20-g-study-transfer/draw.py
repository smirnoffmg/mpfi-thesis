"""E70: draw 15 competitions and a replacement order of their solutions (hypothesis.md)."""

import csv
import random
from collections import defaultdict
from pathlib import Path

SEED = 20261020
N_COMPETITIONS = 15
ROOT = Path(__file__).resolve().parents[2]
SOLUTIONS = ROOT / "data/solutions/solutions.csv"
OUT = Path(__file__).with_name("draws.csv")


def main() -> None:
    by_competition: dict[str, list[dict[str, str]]] = defaultdict(list)
    with SOLUTIONS.open(newline="") as f:
        for row in csv.DictReader(f):
            by_competition[row["competition"]].append(row)
    rng = random.Random(SEED)
    chosen = rng.sample(sorted(by_competition), N_COMPETITIONS)
    with OUT.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["draw", "competition", "order", "ref", "votes", "loc", "status", "reason"])
        for draw, competition in enumerate(chosen, 1):
            solutions = by_competition[competition]
            for order, row in enumerate(rng.sample(solutions, len(solutions)), 1):
                status = "candidate" if order == 1 else "reserve"
                writer.writerow([draw, competition, order, row["ref"], row["votes"], row["loc"], status, ""])
    print(f"{N_COMPETITIONS} competitions -> {OUT}")


if __name__ == "__main__":
    main()
