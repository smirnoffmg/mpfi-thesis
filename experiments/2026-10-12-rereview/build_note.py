"""Build the vault note of the manual step from the 12.10 re-review (batches/verdicts_*.csv)."""
import collections, csv, sys
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).parent
FRAME = Path(__file__).resolve().parents[2] / "data/frame"
OLD = Path(__file__).resolve().parents[1] / "2026-10-11-kaggle-frame/manual-review"
NOTE = Path(__file__).parent / "Отбор соревнований Kaggle — ручной шаг.md"
csv.field_size_limit(1 << 30)

VERDICT = {"include": "включить", "exclude": "исключить", "unclear": "неясно"}
REASON = {"non_tabular": "не таблица (3)", "task": "задача (4)", "not_iid": "оценка требует времени или групп (5)",
          "synthetic": "синтетика (8)", "duplicate": "повтор (9)", "undocumented": "источник не описан (10)",
          "leak": "утечка (11)", "data_use": "данные не скачиваются (13)", "": ""}
DATA_USE = {"research_ok": "можно", "competition_only": "только соревнование", "api_only": "только через API", "unclear": "неясно"}
TASK = {"binary": "бинарная", "multiclass": "многоклассовая", "ordinal": "порядковая", "multilabel": "многометочная", "regression": "регрессия", "other": "другое"}
AUDIT_RULE = {"non_tabular_tag": "тег модальности", "few_notebooks": "< 20 ноутбуков", "too_large": "> 3 ГБ",
              "synthetic_series": "серия Playground", "no_files": "нет файлов", "ranking_metric": "ранжирующая метрика",
              "not_finished": "идёт", "too_many_files": "> 500 файлов"}


AUDIT_NOTE = {
    "whats-cooking-kernels-only": "список ингредиентов — свободный текст",
    "axa-driver-telematics-analysis": "API не отдаёт файлов, данные недоступны",
    "pf2012": "API не отдаёт файлов, данные недоступны",
    "telstra-recruiting-network": "15 Python-ноутбуков; в списке 03.10 снято по той же причине",
}


def cell(t: str) -> str:
    return " ".join(t.replace("|", "/").split())


review = {r["slug"]: r for r in csv.DictReader(open(FRAME / "review.csv", encoding="utf-8"))}
enabled = {}
with open(FRAME / "meta-kaggle-2026-10-11/Competitions.csv", encoding="utf-8") as f:
    for r in csv.DictReader(f):
        if r["Slug"] in review or r["Slug"]:
            enabled[r["Slug"]] = datetime.strptime(r["EnabledDate"], "%m/%d/%Y %H:%M:%S").year
verdicts = {}
for p in sorted((HERE / "batches").glob("verdicts_*.csv")):
    for v in csv.DictReader(open(p, encoding="utf-8")):
        verdicts[v["slug"]] = v
# Consistency pass by the main agent after the user's rule decisions 12.10/7-10; rater files stay untouched.
for c in csv.DictReader(open(HERE / "consistency.csv", encoding="utf-8")):
    v = verdicts[c["slug"]]
    verdicts[c["slug"]] = {**v, "verdict": c["verdict"], "reason": c["reason"],
                           "evidence": f"Согласование {c['decision']}: {c['note']}. Разметчик: {v['evidence']}"}
missing, extra = sorted(set(review) - set(verdicts)), sorted(set(verdicts) - set(review))
if missing or extra:
    sys.exit(f"нет вердикта: {missing}; лишние: {extra}")
bad = [s for s, v in verdicts.items() if v["verdict"] not in VERDICT or v["reason"] not in REASON or (v["verdict"] == "include") != (v["reason"] == "")]
# unclear rows name the condition in question, as in the 11.10 pass
if bad:
    sys.exit(f"вне закрытого списка или причина не по вердикту: {bad}")
old = {}
for p in sorted(OLD.glob("verdicts_batch*.csv")):
    for v in csv.DictReader(open(p, encoding="utf-8")):
        old[v["slug"]] = v["verdict"]
for v in csv.DictReader(open(OLD / "overrides.csv", encoding="utf-8")):
    old[v["slug"]] = v["verdict"]

order = {"unclear": 0, "exclude": 1, "include": 2}
rows = sorted(verdicts.values(), key=lambda v: (order[v["verdict"]], v["reason"], enabled.get(v["slug"], 0), v["slug"]))
counts = collections.Counter(v["verdict"] for v in rows)
reasons = collections.Counter(v["reason"] for v in rows if v["verdict"] != "include")
domains = collections.Counter(v["domain"] for v in rows if v["verdict"] == "include")
changes = collections.Counter((VERDICT[old.get(v["slug"], "unclear")], VERDICT[v["verdict"]]) for v in rows)

out = [
    "---", "date: 2026-10-11", "updated: 2026-10-12", "tags: [диссертация]", "---", "",
    "# Отбор соревнований Kaggle — ручной шаг", "",
    "Шаг 4 отбора Kaggle-страты по [[Критерии включения соревнований Kaggle|критериям включения]] в редакции 12.10 ([[Журнал решений]], 12.10/2–5). "
    f"Автоматический отсев по снимку Meta Kaggle v2347 оставил {len(review)} соревнований (E62, [[Журнал экспериментов]]). "
    "Разметчик — Claude (подагенты по партиям, переразметка 12.10, E64): вердикт по условиям 3, 4, 5, 8, 9, 10, 11 и 13 с дословной цитатой из описания соревнования. "
    "Проверка — ты (один разметчик и проверка, меры согласия нет, 12.10/1): колонка «Твой вердикт» пустая — согласен; несогласие — `включить`, `исключить` или `неясно` и пара слов почему. "
    "Проверка пользователем 12.10.2026: все вердикты приняты. Калибровка разметчика — [[Контрольный набор отбора Kaggle]] (E63). Условия 6 и 7 (нетривиальность, не меньше 3000 строк) проверяются после скачивания. "
    "Год — год открытия соревнования. Строки: сначала «неясно», потом «исключить», потом «включить».", "",
    "## Сводка", "",
    f"Вердиктов: включить {counts['include']}, исключить {counts['exclude']}, неясно {counts['unclear']}.", "",
    "Причины исключения и неясности: " + ", ".join(f"{REASON[r]} — {n}" for r, n in reasons.most_common()) + ".", "",
    "Домены включённых: " + ", ".join(f"{d} — {n}" for d, n in domains.most_common()) + ".", "",
    "Против прохода 11.10 (по старым формулировкам условий): " + ", ".join(f"{a} → {b} — {n}" for (a, b), n in sorted(changes.items()) if a != b) + "; без изменений — " + str(sum(n for (a, b), n in changes.items() if a == b)) + ".", "",
    "## Ручной отбор", "",
    "| № | Соревнование | Год | Задача | Домен | Данные | Вердикт | Довод | Твой вердикт |",
    "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
]
for i, v in enumerate(rows, 1):
    verdict = VERDICT[v["verdict"]] + (f": {REASON[v['reason']]}" if v["reason"] else "")
    out.append(f"| {i} | [{v['slug']}](https://www.kaggle.com/competitions/{v['slug']}) | {enabled.get(v['slug'], '')} | "
               f"{TASK.get(v['task'], v['task'])} | {cell(v['domain'])} | {DATA_USE.get(v['data_use'], v['data_use'])} | {verdict} | {cell(v['evidence'])} | |")
out += ["", "## Аудит автоматических исключений", "",
        "Ожидание О3 гипотезы E62: из 30 случайных автоматических исключений (seed 20261011, 30 из 552) ошибочных не больше трёх. "
        "«Верно» значит, что правило применено к соревнованию правильно. Колонка «Твой вердикт»: пусто — согласен, иначе `ошибка` и почему.", "",
        "| № | Соревнование | Год | Правило | Вердикт | Довод | Твой вердикт |", "| --- | --- | --- | --- | --- | --- | --- |"]
for i, r in enumerate(csv.DictReader(open(FRAME / "audit.csv", encoding="utf-8")), 1):
    facts = {"non_tabular_tag": f"теги: {r['tags']}", "few_notebooks": f"{r['python_notebooks']} Python-ноутбуков",
             "too_large": f"{r['uncompressed_mb']} МБ несжатых данных", "synthetic_series": "выпуск серии по имени",
             "no_files": "API вернул 0 файлов"}.get(r["rule"], "")
    verdict, note = "верно", AUDIT_NOTE.get(r["slug"], facts)
    if r["rule"] == "too_large" and float(r["uncompressed_mb"] or 0) <= 3 * 1024:
        verdict, note = "устарело", f"{r['uncompressed_mb']} МБ: исключено при пороге 1 ГБ, с 11.10 порог 3 ГБ (11.10/8)"
    out.append(f"| {i} | [{r['slug']}](https://www.kaggle.com/competitions/{r['slug']}) | {enabled.get(r['slug'], '')} | "
               f"{AUDIT_RULE.get(r['rule'], r['rule'])} | {verdict} | {cell(note)} | |")
NOTE.write_text("\n".join(out) + "\n", encoding="utf-8")
print(NOTE.name, len(rows), dict(counts))
