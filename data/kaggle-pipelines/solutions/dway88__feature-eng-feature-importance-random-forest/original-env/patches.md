# Правки ноутбука dway88/feature-eng-feature-importance-random-forest для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1).
`patches.json` — запуск с seed автора (0), `patches-noise.json` — шумовой запуск (seed 1); файлы различаются только seed.

- Ввод и вывод: `PATH = "../input/"` → `/work/`; `train.csv` → `train_part.csv`, оба чтения `test.csv`
  (ячейки 110 и 117) → `test_part.csv` — обучающая и отложенная части общего разбиения (20.10/2); посылка в `/work/out/`.
- Пропущены ячейки только с выводом и графиками: 6–8 (`display_all`, `describe`; IPython в окружении нет), 86, 89, 94
  (графики важности; в 94 пересчитывается `fi`, дальше не используемая), 98 (дендрограмма).
- Совместимость: fastai 0.7.0 (ячейка 1 ставит его через pip) не ставится под Python 3.12 — он требует torch 0.3,
  bcolz, opencv. Из ячейки 2 сняты `from fastai.imports import *` и `from fastai.structured import *`, вместо них
  вставлены функции `fastai/structured.py` версии 0.7.0, которые вызывает ноутбук (`add_datepart`, `train_cats`,
  `apply_cats`, `fix_missing`, `numericalize`, `proc_df`, `rf_feat_importance`), без изменений, и импорты, которые
  ноутбук брал из `fastai.imports` (`math`, `re`, `numpy`, `pandas`). Одна правка внутри: `Series.dt.week` удалён в
  pandas 2, неделя берётся из `dt.isocalendar().week` (замена, указанная в документации pandas) и приводится к int64.
  Снят импорт `pandas_summary.DataFrameSummary` (не используется) и `IPython.display.display` (только в пропущенных
  ячейках).
- Seed (решение 01.11 (a)): автор не задаёт seed лесам. Лесу, по важности которого отбираются колонки (ячейка 82), и
  итоговому лесу (ячейка 108) добавлен `random_state=0`, в шумовом запуске `random_state=1`. Остальные леса (ячейки 78,
  92, 99–104) только печатают оценки, на посылку не влияют и оставлены без seed.
- `/work/` при запуске на Mac подставляется путём рабочей папки.
