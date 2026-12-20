"""E75: c of each pipeline per type and row share, as a flat table for the NIR 3 figure.

Usage (in the working copy, next to analyse.py): python export_by_pipeline.py by_pipeline.csv

Uses analyse.ladder() and analyse.by_pipeline(), so c is the same as in results.txt. The
queue (dataset/ces/ladder/queue.db) and the stored predictions are not published; this table
is what scripts/nir3_figures.py reads.
"""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyse  # noqa: E402

records = analyse.ladder()
tables = []
for kind in analyse.TYPES:
    t = analyse.by_pipeline(records, kind)[list(analyse.DOSES)]
    t = t.reset_index().melt(id_vars="slug", var_name="share", value_name="c")
    t.insert(1, "type", kind)
    tables.append(t)
df = pd.concat(tables).dropna().sort_values(["type", "slug", "share"])
df.to_csv(sys.argv[1], index=False, float_format="%.6f")
