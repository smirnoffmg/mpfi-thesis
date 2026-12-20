"""Build the vault note with the manual-review and audit tables from verdicts_batch*.csv."""
import collections
import csv
import sys
from pathlib import Path

HERE = Path(__file__).parent
FRAME = Path(__file__).resolve().parents[3] / "data/frame"
NOTE = HERE / "Отбор соревнований Kaggle — ручной шаг.md"

VERDICT = {"include": "включить", "exclude": "исключить", "unclear": "неясно"}
REASON = {
    "non_tabular": "не таблица (3)", "task": "задача (4)", "not_iid": "строки зависимы (5)",
    "deterministic": "детерминированность (6)", "synthetic": "синтетика (8)",
    "duplicate": "повтор (9)", "undocumented": "источник не описан (10)", "leak": "утечка (11)",
    "data_use": "использование данных (13)", "": "",
}
DATA_USE = {"research_ok": "можно", "competition_only": "только соревнование", "api_only": "только через API", "unclear": "неясно"}
TASK = {"binary": "бинарная", "multiclass": "многоклассовая", "ordinal": "порядковая", "multilabel": "многометочная", "regression": "регрессия", "other": "другое"}
AUDIT_RULE = {
    "non_tabular_tag": "тег модальности", "few_notebooks": "< 20 ноутбуков", "too_large": "> 1 ГБ",
    "synthetic_series": "серия Playground", "no_files": "нет файлов", "ranking_metric": "ранжирующая метрика",
    "not_finished": "идёт", "too_many_files": "> 500 файлов",
}
AUDIT_NOTE = {
    "whats-cooking-kernels-only": "список ингредиентов — свободный текст",
    "axa-driver-telematics-analysis": "API не отдаёт файлов, данные недоступны",
    "pf2012": "API не отдаёт файлов, данные недоступны",
    "telstra-recruiting-network": "15 Python-ноутбуков; в списке 03.10 снято по той же причине",
}


def cell(text: str) -> str:
    return " ".join(text.replace("|", "/").split())


review = {r["slug"]: r for r in csv.DictReader(open(FRAME / "review.csv", encoding="utf-8"))}
verdicts = []
for path in sorted(HERE.glob("verdicts_batch*.csv")):
    verdicts += list(csv.DictReader(open(path, encoding="utf-8")))
# Second pass by Claude after the student dropped criterion 13 (11.10.2026); agent rows stay as they were.
overrides = {r["slug"]: r for r in csv.DictReader(open(HERE / "overrides.csv", encoding="utf-8"))}
verdicts = [{**v, **overrides[v["slug"]]} if v["slug"] in overrides else v for v in verdicts]
by_slug = {v["slug"]: v for v in verdicts}
missing = sorted(set(review) - set(by_slug))
extra = sorted(set(by_slug) - set(review))
if missing or extra:
    sys.exit(f"нет вердикта: {missing}; лишние: {extra}")
bad = [v["slug"] for v in verdicts if v["verdict"] not in VERDICT or v["reason"] not in REASON]
if bad:
    sys.exit(f"вне закрытого списка: {bad}")

order = {"unclear": 0, "exclude": 1, "include": 2}
rows = sorted(verdicts, key=lambda v: (order[v["verdict"]], v["reason"], review[v["slug"]]["deadline"]))
counts = collections.Counter(v["verdict"] for v in verdicts)
reasons = collections.Counter(v["reason"] for v in verdicts if v["verdict"] != "include")
domains = collections.Counter(v["domain"] for v in verdicts if v["verdict"] == "include")

out = [
    "---", "date: 2026-10-11", "tags: [диссертация]", "---", "",
    "# Отбор соревнований Kaggle — ручной шаг", "",
    "Часть Б диссертации, шаг 4 отбора ([[Критерии включения соревнований Kaggle|«Критерии включения (редакция 11.10.2026)»]]). "
    f"Автоматический отсев по снимку Meta Kaggle v2347 оставил {len(review)} соревнований (эксперимент E62, [[Журнал экспериментов]]; с 11.10 порог данных 3 ГБ). "
    "Первый разметчик — Claude: вердикт по условиям 3–5, 8–11 и 13 с доводом из описания данных, обзора и правил соревнования. "
    "Второй разметчик — ты: колонка «Твой вердикт» пустая — согласен; несогласие — одно слово (`включить`, `исключить`, `неясно`) и, если нужно, пара слов почему. "
    "Условия 6 и 7 (нетривиальность, не меньше 3000 строк) проверяются после скачивания данных. Строки отсортированы: сначала «неясно», потом «исключить», потом «включить».", "",
    "## Сводка", "",
    f"Вердиктов: включить {counts['include']}, исключить {counts['exclude']}, неясно {counts['unclear']}.", "",
    "Причины исключения и неясности: " + ", ".join(f"{REASON[r]} — {n}" for r, n in reasons.most_common()) + ".", "",
    "Домены включённых: " + ", ".join(f"{d} — {n}" for d, n in domains.most_common()) + ".", "",
    "## Решение 11.10: условие 13 снято", "",
    "В первом проходе 23 соревнования выпали только по условию 13: в стандартных правилах Kaggle примерно с 2014 г. стоит «Unless otherwise permitted by the terms of the Competition Website, Participants must use the Data solely for the purpose and duration of the Competition» (сверено по тексту правил в Meta Kaggle у `otto`, `allstate`, `mercedes`). "
    "Решением пользователя от 11.10 условие о праве на использование данных из отбора снято; колонка «Данные» остаётся сведениями. "
    "Остаётся требование выполнимости: обучающие данные должны скачиваться (соревнования с данными только через API инференса исключаются, таких среди 23 не было). "
    "23 строки пересмотрены вторым проходом Claude по остальным условиям, их довод начинается словами «Условие 13 снято 11.10». "
    "Риск записан в [[Угрозы валидности CES]].", "",
    "## Ручной отбор", "",
    "| № | Соревнование | Год | Задача | Домен | Данные | Мой вердикт | Довод | Твой вердикт |",
    "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
]
for i, v in enumerate(rows, 1):
    r = review[v["slug"]]
    verdict = VERDICT[v["verdict"]] + (f": {REASON[v['reason']]}" if v["reason"] else "")
    out.append(
        f"| {i} | [{v['slug']}](https://www.kaggle.com/competitions/{v['slug']}) | {r['deadline'][:4]} | "
        f"{TASK.get(v['task'], v['task'])} | {v['domain']} | {DATA_USE.get(v['data_use'], v['data_use'])} | "
        f"{verdict} | {cell(v['evidence'])} | |"
    )
out += [
    "", "## Аудит автоматических исключений", "",
    "Ожидание О3 гипотезы E62: из 30 случайных автоматических исключений (seed 20261011, 30 из 552) ошибочных не больше трёх. "
    "Мой вердикт «верно» значит, что правило применено к соревнованию правильно; годится ли само правило, этот аудит не проверяет. "
    "Колонка «Твой вердикт»: пусто — согласен, иначе `ошибка` и почему.", "",
    "| № | Соревнование | Год | Правило | Мой вердикт | Довод | Твой вердикт |",
    "| --- | --- | --- | --- | --- | --- | --- |",
]
for i, r in enumerate(csv.DictReader(open(FRAME / "audit.csv", encoding="utf-8")), 1):
    facts = {
        "non_tabular_tag": f"теги: {r['tags']}",
        "few_notebooks": f"{r['python_notebooks']} Python-ноутбуков",
        "too_large": f"{r['uncompressed_mb']} МБ несжатых данных",
        "synthetic_series": "выпуск серии по имени",
        "no_files": "API вернул 0 файлов",
    }.get(r["rule"], "")
    note = AUDIT_NOTE.get(r["slug"], facts)
    out.append(
        f"| {i} | [{r['slug']}](https://www.kaggle.com/competitions/{r['slug']}) | {r['deadline'][:4]} | "
        f"{AUDIT_RULE.get(r['rule'], r['rule'])} | верно | {cell(note)} | |"
    )
NOTE.write_text("\n".join(out) + "\n", encoding="utf-8")
print(NOTE, len(rows), counts)
