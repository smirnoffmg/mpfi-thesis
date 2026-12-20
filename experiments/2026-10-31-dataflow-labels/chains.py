"""The prototype's deepest column chain (line numbers) for each labelled notebook."""

import ast
import json
import sys
from pathlib import Path

from mpfi.dataflow import _ancestors, _Flow

HERE = Path(__file__).parent
SOURCES = HERE.parents[1] / "dataset/kaggle_solutions/_mpfi"
wanted = set(sys.argv[1:])

for line in (HERE / "labels.jsonl").read_text().splitlines():
    label = json.loads(line)
    if wanted and label["ref"].split("/")[0] not in wanted:
        continue
    source = (SOURCES / label["ref"].replace("/", "__") / "main.py").read_text(
        errors="replace"
    )
    flow = _Flow(ast.parse(source))
    flow.block(flow_tree := ast.parse(source).body) if False else None
    flow = _Flow(tree := ast.parse(source))
    flow.block(tree.body)
    if not flow.sinks:
        print(label["ref"], "no sink")
        continue
    _, features = flow.sinks[-1]
    within = _ancestors(flow.cols, features.all_reads() | set(features.extra))
    depth: dict[int, int] = {}
    best: dict[int, int | None] = {}
    for n in sorted(within):
        node = flow.cols[n]
        parents = [p for p in node.parents if p in within]
        top = max(parents, key=lambda p: depth[p], default=None)
        depth[n] = int(node.deriving) + (depth[top] if top is not None else 0)
        best[n] = top
    end = max(within, key=lambda n: depth[n])
    chain = []
    n: int | None = end
    while n is not None:
        if flow.cols[n].deriving:
            chain.append(flow.cols[n].line)
        n = best[n]
    print(f"{label['ref']}: tool {depth[end]}, manual {label['pdd']}")
    print("  tool lines  :", " <- ".join(map(str, chain)))
    print("  manual chain:", label["chain"][:200])
