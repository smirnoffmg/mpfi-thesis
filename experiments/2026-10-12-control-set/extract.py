"""Facts that decide one inclusion condition, for the E63 control set candidates."""
import csv, json, re, sys
from pathlib import Path

csv.field_size_limit(sys.maxsize)
ROOT = Path(__file__).resolve().parents[2] / "data/frame"
OUT = Path(__file__).with_name("candidates.csv")

MEDIA = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".dcm", ".wav", ".mp3", ".flac", ".bmp", ".gif", ".npy", ".mp4"}
MULTI_METRIC = re.compile(r"column.?wise|multi.?target|mcrmse|multi.?label|mean .* over (?:the )?(?:columns|targets)", re.I)
TIME_SPLIT = re.compile(r"[^.]{0,160}\b(?:test set|test data|training set|train set)\b[^.]{0,200}\b(?:later|after|following|future|prior|before|subsequent|date|month|week|year)s?\b[^.]{0,120}\.", re.I)
RANDOM_SPLIT = re.compile(r"[^.]{0,160}\b(?:random(?:ly)?)\b[^.]{0,40}\b(?:split|sampl|divid|select|partition)[^.]{0,160}\.", re.I)
GEN = re.compile(r"[^.]{0,160}\b(?:synthetic(?:ally)?|generated from|artificial(?:ly)?)\b[^.]{0,160}\.", re.I)
DUP = re.compile(r"-kernels-only$|-(?:20\d\d)$")

def strip_html(t: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", t or ""))

def main() -> None:
    review = {r["slug"]: r for r in csv.DictReader(open(ROOT / "review.csv", encoding="utf-8"))}
    meta = {}
    with open(ROOT / "meta-kaggle-2026-10-11/Competitions.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["Slug"] in review:
                meta[r["Slug"]] = r
    slugs = set(review)
    rows = []
    for slug, r in review.items():
        m = meta.get(slug, {})
        text = " ".join(strip_html(m.get(k, "")) for k in ("Overview", "EvaluationAlgorithmDescription", "DatasetDescription"))
        exts = set(json.loads(r["extensions"] or "{}"))
        base = DUP.sub("", slug)
        rows.append({
            "slug": slug,
            "media_ext": " ".join(sorted(exts & MEDIA)),
            "multi_metric": r["metric"] if MULTI_METRIC.search(r["metric"] or "") else "",
            "time_split": " | ".join(x.strip() for x in TIME_SPLIT.findall(text)[:2]),
            "random_split": " | ".join(x.strip() for x in RANDOM_SPLIT.findall(text)[:2]),
            "generation": " | ".join(x.strip() for x in GEN.findall(text)[:1]) if r["mentions_generation"] in ("True", "1", "true") else "",
            "duplicate_of": base if base != slug and base in slugs else "",
            "first_verdict": r.get("rule", ""),
        })
    with open(OUT, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    for k in ("media_ext", "multi_metric", "time_split", "random_split", "generation", "duplicate_of"):
        print(k, sum(1 for x in rows if x[k]))

if __name__ == "__main__":
    main()
