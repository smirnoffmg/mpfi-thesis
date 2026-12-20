# Артефакты исследования, НИР 3

Смирнов М. Г. Тема: «Измерение технического долга в ML-проектах: индекс структурной хрупкости пайплайна (MPFI) и его эмпирическая валидация». Связь каждого артефакта с шагом методики и результатом описана в документе «Артефакты исследования» в папке `01 — Финал`, наборы данных — в приложении А «Описание данных эксперимента» там же.

## Журнал экспериментов

[MPFI_журнал экспериментов_Смирнов М.Г._ДС_НИР 3_финал.pdf](<MPFI_журнал экспериментов_Смирнов М.Г._ДС_НИР 3_финал.pdf>) — все эксперименты с гипотезой и критерием, результатом, итогом и путём к артефактам. Номера E57, E72 и другие в остальных документах — номера строк этого журнала.

## Код индекса MPFI и меры CES

Репозиторий <https://github.com/smirnoffmg/mpfi>:

| Ветка | Коммит | Что в ней |
| --- | --- | --- |
| `main` | [`9e98a1bdcc5ccaaa63cdb8f6b3365344e53064c3`](https://github.com/smirnoffmg/mpfi/tree/9e98a1bdcc5ccaaa63cdb8f6b3365344e53064c3) | индекс MPFI (FCI, PDD, SCC) и возмущения CES (`mpfi.ces`) |
| `dataflow-prototype` | [`f8b45ec896e522eba80204254887835afcc26f8a`](https://github.com/smirnoffmg/mpfi/tree/f8b45ec896e522eba80204254887835afcc26f8a) | прототип `mpfi.dataflow` для ноутбуков |

## Данные

| Папка | Что в ней | Шаг методики |
| --- | --- | --- |
| [data/frame](https://github.com/smirnoffmg/mpfi-thesis/tree/main/data/frame) | рамка Meta Kaggle (12 483 соревнования), вердикты ручного отбора, проверки по данным, выборка 26 соревнований | отбор соревнований, разд. 2.4.2–2.4.4 |
| [data/solutions](https://github.com/smirnoffmg/mpfi-thesis/tree/main/data/solutions) | список 721 решения | отбор решений, разд. 2.4.5 |
| [data/transfer](https://github.com/smirnoffmg/mpfi-thesis/tree/main/data/transfer) | журнал сверки переноса (`ledger.csv`), копии, план переноса | перенос в адаптеры, разд. 2.5 |
| [data/kaggle-pipelines](https://github.com/smirnoffmg/mpfi-thesis/tree/main/data/kaggle-pipelines) | оригиналы ноутбуков, адаптеры, файлы сверки | перенос и прогоны CES, разд. 2.3, 2.5 |

Данные соревнований Kaggle не публикуются: правила соревнований ограничивают их использование. Как их скачать, описано в приложении А.

## Эксперименты и скрипты

- [experiments](https://github.com/smirnoffmg/mpfi-thesis/tree/main/experiments) — гипотезы, скрипты и итоги экспериментов НИР 3; сводная таблица «каталог — номер — вопрос — итог — где используется» в [experiments/README.md](https://github.com/smirnoffmg/mpfi-thesis/blob/main/experiments/README.md).
- [scripts](https://github.com/smirnoffmg/mpfi-thesis/tree/main/scripts) — рисунки отчёта (`nir3_figures.py`), заполнение формы отчёта (`nir3_report_docx.py`), выгрузка заметки в markdown (`vault_note_to_md.py`).

Рисунки отчёта строятся из корня репозитория mpfi-thesis командой:

```
uv run --no-project --with numpy,pandas,matplotlib,scipy python -I scripts/nir3_figures.py
```

Файлы появляются в `build/nir3-figures/`: `sample.png` (рисунок 1), `results.png` (рисунок 2), `noise_synthetic.png` (рисунок 3), `noise_real.png` и `actuality.png` (слайды).
