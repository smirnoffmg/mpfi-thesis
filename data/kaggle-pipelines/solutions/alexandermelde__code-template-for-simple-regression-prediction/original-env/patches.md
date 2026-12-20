# Правки ноутбука alexandermelde/code-template-for-simple-regression-prediction для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1).

- Ввод: `../input/train.csv`, `../input/test.csv` → `/work/train_part.csv`, `/work/test_part.csv` (обучающая и
  отложенная части общего разбиения, 20.10/2; `tools/parts.py`).
- Вывод: `submission.csv` → `/work/seed_a/submission.csv` (`patches.json`) и `/work/seed_b/submission.csv`
  (`patches-noise.json`), с `float_format="%.17g"`; чтение посылки в ячейке 8 — по тому же пути.
- Ячейки не пропускаются; правок совместимости нет: оба запуска прошли без ошибок и предупреждений
  (`run_a.log`: «RMLS Error on Val Dataset: 2.4853557328224745»). `inplace=True` в коде нет.
- Шумовой запуск: менять нечего. Единственный случайный шаг — `train_test_split(..., random_state=56)`, seed
  автора, остаётся фиксированным (правило Seeds); `KNeighborsRegressor` и масштабирование детерминированы.
  Поэтому `patches-noise.json` отличается от `patches.json` только папкой вывода; шумовой запуск меряет
  невоспроизводимость самого запуска (посылки совпали побайтно).
