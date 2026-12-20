"""Rebuild the rules-acceptance list in the vault from the accepted 12.10 verdicts.

entered.txt: slugs from `uvx kaggle competitions list --group entered -v -p N` for every page N (20 per page) until empty.
"""
import csv
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).parent
FRAME = Path(__file__).resolve().parents[2] / "data/frame"
NOTE = Path(__file__).parent / "Принятие правил Kaggle.md"
DATA_USE = {"research_ok": "можно", "competition_only": "только соревнование", "api_only": "только через API", "unclear": "неясно"}
csv.field_size_limit(1 << 30)

verdicts = {}
for p in sorted((HERE / "batches").glob("verdicts_*.csv")):
    for v in csv.DictReader(open(p, encoding="utf-8")):
        verdicts[v["slug"]] = v
for c in csv.DictReader(open(HERE / "consistency.csv", encoding="utf-8")):
    verdicts[c["slug"]] = {**verdicts[c["slug"]], "verdict": c["verdict"], "reason": c["reason"]}
year = {}
with open(FRAME / "meta-kaggle-2026-10-11/Competitions.csv", encoding="utf-8") as f:
    for r in csv.DictReader(f):
        if r["Slug"] in verdicts:
            year[r["Slug"]] = datetime.strptime(r["EnabledDate"], "%m/%d/%Y %H:%M:%S").year
entered = set((HERE / "entered.txt").read_text().split())


def table(kind: str) -> list[str]:
    sel = sorted((v for v in verdicts.values() if v["verdict"] == kind), key=lambda v: (year[v["slug"]], v["slug"]))
    out = ["| № | Соревнование | Год | Данные | Принято |", "| --- | --- | --- | --- | --- |"]
    for i, v in enumerate(sel, 1):
        s = v["slug"]
        out.append(f"| {i} | [{s}](https://www.kaggle.com/competitions/{s}/rules) | {year[s]} | {DATA_USE[v['data_use']]} | {'да' if s in entered else ''} |")
    return out, len(sel)


old = NOTE.read_text(encoding="utf-8")
access = old[old.index("## Доступ к Kaggle"):]
if "постранич" not in access:
    access = access.rstrip("\n") + "\n- **Список принятых соревнований** (`competitions list --group entered`) отдаётся страницами по 20; без `-p 2`, `-p 3`… часть принятых теряется (12.10.2026).\n"
inc, n_inc = table("include")
unc, n_unc = table("unclear")
done = sorted(s for s in entered if s in verdicts and verdicts[s]["verdict"] in ("include", "unclear"))
lines = [
    "---", "date: 2026-10-11", "updated: 2026-10-12", "tags: [диссертация]", "---", "",
    "# Принятие правил Kaggle", "",
    "Данные соревнования скачиваются через API только после того, как правила приняты на сайте; через API принять их нельзя (раздел «Доступ к Kaggle» ниже). "
    "Ссылки ведут на вкладку Rules, кнопка там называется «I Understand and Accept», «Join Competition» или «Late Submission».", "",
    f"Список собран 12.10.2026 по принятым вердиктам ручного шага ([[Отбор соревнований Kaggle — ручной шаг]], E64): {n_inc} соревнований «включить» и {n_unc} «неясно» — "
    "у вторых условие решается по самим данным, поэтому их правила тоже нужно принять. Колонка «Данные» — пункт правил об использовании данных; условием отбора он не служит (11.10/7). "
    "Колонка «Принято» заполнена по `uvx kaggle competitions list --group entered -p N` (ответ постраничный, по 20) на 12.10.2026" + (f" (уже приняты: {', '.join('`'+s+'`' for s in done)})" if done else "") + "; после принятия поставь «да» или попроси перепроверить по API.", "",
    f"## Включить ({n_inc})", "", *inc, "",
    f"## Неясно ({n_unc})", "", *unc, "",
    access.rstrip("\n"),
]
NOTE.write_text("\n".join(lines) + "\n", encoding="utf-8")
print(NOTE.name, n_inc, n_unc, done)
