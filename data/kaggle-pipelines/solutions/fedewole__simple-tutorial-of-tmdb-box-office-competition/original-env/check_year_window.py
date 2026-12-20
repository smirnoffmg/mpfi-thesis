"""06.11 (aj): the features must not move when the calendar year does.

Run with the adapter env's python: check_year_window.py FRAME.parquet
Each pass is a fresh process, because dateutil reads the clock when it is imported: one with
the real clock, one with time.localtime mocked to the year 2027. The unfixed pd.to_datetime is
the control: it must move the 7 rows dated '76', or the mock did not reach dateutil.
"""

import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ADAPTER = HERE.parent / "adapter.py"
PATCHES = ("patches.json", "patches-noise.json")
TARGET = "revenue"


def mock_clock(year: int) -> None:
    real = time.localtime

    def localtime(*args: float) -> time.struct_time:
        return time.struct_time((year, *tuple(real(*args))[1:]))

    time.localtime = localtime


def patched_cell(name: str) -> str:
    replacements = json.loads((HERE / name).read_text())["replace"]
    return next(new for old, new in replacements if old.startswith("release_date=pd.to_datetime"))


def one_pass(frame_path: str, out: str) -> None:
    import importlib.util

    import pandas as pd

    spec = importlib.util.spec_from_file_location("adapter_under_check", ADAPTER)
    assert spec is not None and spec.loader is not None
    adapter = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = adapter
    spec.loader.exec_module(adapter)

    frame = pd.read_parquet(frame_path)
    results = {"control": pd.to_datetime(frame["release_date"].astype(object))}
    df = frame[["release_date"]].astype(object)
    for name in PATCHES:
        scope = {"pd": pd, "df": df}
        exec(patched_cell(name), scope)
        results[name] = scope["release_date"]
    features = adapter.AuthorFeatures(first_part=2400).transform(frame.drop(columns=[TARGET]))
    pd.DataFrame(results).astype("datetime64[s]").to_parquet(Path(out) / "dates.parquet")
    features.set_axis([str(i) for i in range(features.shape[1])], axis=1).to_parquet(Path(out) / "features.parquet")


def child(frame_path: str, out: str, year: int | None) -> None:
    command = [sys.executable, "-I", __file__, "--pass", frame_path, out, str(year or 0)]
    subprocess.run(command, check=True)


def main(frame_path: str) -> None:
    import pandas as pd

    with tempfile.TemporaryDirectory() as tmp:
        now, later = Path(tmp) / "now", Path(tmp) / "later"
        now.mkdir()
        later.mkdir()
        child(frame_path, str(now), None)
        child(frame_path, str(later), 2027)
        dates_now, dates_later = (pd.read_parquet(d / "dates.parquet") for d in (now, later))
        features_now, features_later = (pd.read_parquet(d / "features.parquet") for d in (now, later))

    two_digits = pd.read_parquet(frame_path)["release_date"].astype(str).str.rsplit("/", n=1).str[1]
    rows76 = two_digits == "76"
    moved = dates_now["control"] != dates_later["control"]
    print(f"rows dated '76': {int(rows76.sum())}")
    print(f"control (bare pd.to_datetime) rows moved by 2027: {int(moved.sum())}, "
          f"all dated '76': {bool((moved == rows76).all())}, "
          f"now {sorted(dates_now.loc[rows76, 'control'].dt.year.unique())} "
          f"mocked {sorted(dates_later.loc[rows76, 'control'].dt.year.unique())}")
    assert rows76.sum() == 7 and (moved == rows76).all()
    for name in PATCHES:
        changed = int((dates_now[name] != dates_later[name]).sum())
        print(f"{name}: rows moved by 2027: {changed}; equal to the bare parse of 2026: "
              f"{bool((dates_now[name] == dates_now['control']).all())}")
        assert changed == 0 and (dates_now[name] == dates_now["control"]).all()
    pd.testing.assert_frame_equal(features_now, features_later, check_exact=True)
    print(f"adapter feature matrix {features_now.shape}: identical under 2027 (exact)")


if __name__ == "__main__":
    if sys.argv[1] == "--pass":
        if int(sys.argv[4]):
            mock_clock(int(sys.argv[4]))
        one_pass(sys.argv[2], sys.argv[3])
    else:
        main(sys.argv[1])
