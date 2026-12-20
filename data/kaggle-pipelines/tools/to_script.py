"""E71: the author's notebook as a script with only input, output and skipped cells changed.

Usage: to_script.py NOTEBOOK OUT.py PATCHES.json
PATCHES: {"skip_cells": [...], "replace": [[old, new], ...]}; every replacement must hit exactly once.
"""

import json
import sys
from pathlib import Path

notebook, out, patches = Path(sys.argv[1]), Path(sys.argv[2]), json.loads(Path(sys.argv[3]).read_text())
if notebook.suffix == ".ipynb":
    cells = json.loads(notebook.read_text())["cells"]
    chunks = [
        f"# --- cell {i}\n" + "".join(c["source"])
        for i, c in enumerate(cells)
        if c["cell_type"] == "code" and i not in set(patches.get("skip_cells", []))
    ]
    # Notebook magics and shell escapes are not Python; they never touch the model. They start
    # a line: an indented % is the continuation of a string format.
    source = "\n\n".join(
        "\n".join(l for l in chunk.splitlines() if not l.startswith(("%", "!"))) for chunk in chunks
    )
else:
    source = notebook.read_text()
for old, new in patches.get("replace", []):
    assert source.count(old) == 1, f"replacement must hit once: {old!r} ({source.count(old)})"
    source = source.replace(old, new)
out.write_text(source + "\n")
print(out)
