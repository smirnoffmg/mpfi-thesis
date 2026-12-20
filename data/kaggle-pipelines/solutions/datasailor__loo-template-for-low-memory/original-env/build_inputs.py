"""E71: the six input files of the author's script from tools/parts.py's output.

Usage: build_inputs.py RAW_DIR WORKDIR
RAW_DIR holds Kaggle's train_categorical.csv.zip and train_date.csv.zip; WORKDIR holds
train_part.csv and test_part.csv. train_/test_numeric.csv are the parts without the columns
the adapter adds (the seven categorical ones, DateCount, DateMedian); train_/test_categorical
and train_/test_date.csv are the lines of Kaggle's training files for the parts' Ids, byte
for byte, with the header. Both parts are written for rows of Kaggle's train, since the
holdout comes from it.
"""

import io
import sys
import zipfile
from pathlib import Path

import pandas as pd

ADDED = ['L1_S24_F1510', 'L1_S24_F1525', 'L1_S24_F1559', 'L1_S24_F1582', 'L1_S24_F1827',
         'L3_S32_F3851', 'L3_S32_F3854', 'DateCount', 'DateMedian']


def raw_lines(archive: Path, wanted: dict[str, list[int]], work: Path, kind: str) -> None:
    outs = {part: (work / f"{part}_{kind}.csv").open("w") for part in wanted}
    sets = {part: set(ids) for part, ids in wanted.items()}
    seen: dict[str, list[int]] = {part: [] for part in wanted}
    with zipfile.ZipFile(archive) as z, z.open(z.namelist()[0]) as raw:
        lines = io.TextIOWrapper(raw, newline="")
        header = next(lines)
        for out in outs.values():
            out.write(header)
        for line in lines:
            row_id = int(line[: line.index(",")])
            for part, ids in sets.items():
                if row_id in ids:
                    outs[part].write(line)
                    seen[part].append(row_id)
    for part, out in outs.items():
        out.close()
        assert seen[part] == wanted[part], f"{part}_{kind}: Ids not in the part's order"


def main(raw: Path, work: Path) -> None:
    wanted = {}
    for part in ("train", "test"):
        frame = pd.read_csv(work / f"{part}_part.csv", low_memory=False)
        frame.drop(columns=ADDED).to_csv(work / f"{part}_numeric.csv", index=False)
        wanted[part] = frame["Id"].tolist()
    raw_lines(raw / "train_categorical.csv.zip", wanted, work, "categorical")
    raw_lines(raw / "train_date.csv.zip", wanted, work, "date")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
