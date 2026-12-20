# Правки ноутбука quentinmonmousseau/ml-workflow-lightgbm-0-37-randomforest-0-39 для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, LightGBM 4.7.0).
Запуск с seed автора — `patches.json`, шумовой — `patches-noise.json`; файлы отличаются только
seed LightGBM и папкой посылки.

- Входные файлы: `build_inputs.py WORKDIR` пишет `train_author.csv` — обучающая часть общего разбиения
  с колонкой `dropoff_datetime`, взятой по `id` из `train.zip` соревнования (в общей таблице её нет
  по 12.10/12; ячейка 34 удаляет её по имени, модели она не нужна).
- Ввод: `../input/train.csv` → `/work/train_author.csv`, `../input/test.csv` → `/work/test_part.csv`
  (отложенная часть без цели).
- Вывод: `sub.csv` → `/work/seed_a/sub.csv` (шумовой запуск — `/work/seed_b/sub.csv`).
- Пропущены ячейки графиков 19, 23, 24, 28, 38, 41, 44; в ячейке 30 сняты строки графика, логарифм цели
  оставлен; сняты импорты matplotlib и seaborn (`%matplotlib inline` и `%%time` убирает to_script.py).
- Совместимость: `dt.week` (удалён в pandas 2) → `dt.isocalendar().week.astype('int64')` — тот же
  номер недели ISO, тип int64, как у старого `dt.week`; в `lgb_params` добавлено `'num_threads': 4`
  (по умолчанию LightGBM берёт все ядра; адаптер обучается в 4 потока, CES_N_JOBS=4).
- Seed: автор seed не задаёт, LightGBM тогда берёт `feature_fraction_seed` 2 по умолчанию; bagging
  без `bagging_freq` выключен, так что случайный шаг один — `feature_fraction` 0.9. Запуск автора
  оставлен без seed (это seed 2 адаптера); шумовой запуск: `'seed': 3, 'feature_fraction_seed': 3`.
- В метаданных ядра `enable_gpu: true`, но параметры LightGBM устройство не задают — автор обучал на CPU,
  смены вычислителя нет.
