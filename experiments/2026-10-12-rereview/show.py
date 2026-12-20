"""Print what a reviewer needs to judge one Kaggle competition: python3 -I show.py <slug> [...]"""
import csv, json, re, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2] / "data/frame"
csv.field_size_limit(1 << 30)
review = {r["slug"]: r for r in csv.DictReader(open(ROOT / "review.csv", encoding="utf-8"))}
audit = {r["slug"]: r for r in csv.DictReader(open(ROOT / "audit.csv", encoding="utf-8"))}
wanted = set(sys.argv[1:])
meta = {}
with open(ROOT / "meta-kaggle-2026-10-11" / "Competitions.csv", encoding="utf-8") as fh:
    for row in csv.DictReader(fh):
        if row["Slug"] in wanted:
            meta[row["Slug"]] = row


def clean(text: str) -> str:
    text = re.sub(r"<[^>]+>", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def data_paragraphs(rules: str) -> str:
    text = clean(rules)
    sentences = re.findall(r"[^.!?]*\bdata\b[^.!?]*[.!?]", text, re.I)
    keep = [s.strip() for s in sentences if re.search(r"\b(use|access|purpose|commercial|licen|research|redistribut|academic|publish)", s, re.I)]
    return " ¶ ".join(dict.fromkeys(keep))[:3000]


for slug in sys.argv[1:]:
    r = review.get(slug) or audit.get(slug) or {}
    m = meta.get(slug, {})
    print("=" * 100)
    print(f"SLUG: {slug}  |  {m.get('Title', '')}")
    print(f"category={m.get('HostSegmentTitle')} deadline={m.get('DeadlineDate')} metric={m.get('EvaluationAlgorithmName')}")
    print(f"tags={r.get('tags')} kernels_only={m.get('OnlyAllowKernelSubmissions')} license={m.get('LicenseName')}")
    print(f"uncompressed_mb={r.get('uncompressed_mb')} n_files={r.get('n_files')} extensions={r.get('extensions')}")
    print(f"python_notebooks={r.get('python_notebooks')} ml_titled_top100={r.get('ml_titled_top100')} sort={r.get('notebook_sort', '')}")
    print(f"auto_rule={r.get('rule', '')}")
    print(f"top_titles: {r.get('top_titles')}")
    print(f"DATASET DESCRIPTION: {clean(m.get('DatasetDescription', ''))[:3000]}")
    print(f"OVERVIEW: {clean(m.get('Overview', ''))[:1500]}")
    print(f"RULES (data paragraphs): {data_paragraphs(m.get('Rules', ''))}")
