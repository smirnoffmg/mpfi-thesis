# Правки ноутбука kyuhwanjung2/don-tgetkicked-abl для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, numpy 2.5.3).
`patches.json` — прогон с seed автора, `patches-noise.json` — шумовой прогон; пути — заглушка `/work/`.

- Ввод: `/kaggle/input/DontGetKicked/training.csv`, `test.csv` → обучающая и отложенная части общего разбиения
  (`train_part.csv`, `test_part.csv`); `example_entry.csv` (только колонка RefId под посылку) → колонка `RefId`
  из `test_part.csv`.
- Вывод: посылка `base.csv` → `/work/seed_a/base.csv` (seed автора) и `/work/seed_b/base.csv` (шумовой прогон).
- Совместимость: `pd.set_option('future.infer_string', False)` — строки читаются как object, как в pandas автора.
  Без неё ячейка 21 (`train2.dtypes == object`) не находит текстовых колонок, и `model.fit` падает:
  `ValueError: could not convert string to float: 'ADESA'` (проверено пробным прогоном).
- Seed (01.11 (a)): у леса автора нет `random_state` (ячейка 26) — он берёт глобальный генератор numpy, по
  умолчанию не зафиксированный. Прогон с seed автора: `random_state = 0`, шумовой: `random_state = 1`.
- Потоки: `n_jobs = -1` → `n_jobs = 4` (общие 12 ядер); на результат леса число потоков не влияет.
