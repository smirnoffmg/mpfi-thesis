# Правки скрипта titericz/done-done-3 для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, xgboost 3.4.1).

- Ввод и вывод: `../input/train.csv`, `test.csv` → обучающая и отложенная части общего разбиения
  (`/private/tmp/titericz-done3/work/train_part.csv`, `test_part.csv`, рабочий каталог сверки); посылка
  `xgboost_benchmark.csv` → `/private/tmp/titericz-done3/work/seed_a/` (шумовой запуск — `seed_b/`).
- Совместимость: правок не понадобилось. `reg:linear` и `silent` не тронуты: xgboost 3.4.1 принимает
  `reg:linear` как псевдоним `reg:squarederror` (с предупреждением), `silent` не использует (предупреждение);
  `model.predict(xgtest)` без `ntree_limit` и сегодня предсказывает всеми деревьями.
- Пропусков нет: скрипт выполняется целиком.
- Потоки: оригинал запускается с `OMP_NUM_THREADS=4`, адаптер с `CES_N_JOBS=4`, код не меняется.
- Шум (`patches-noise.json`): в `params` добавлен `params["seed"] = 1` (у автора seed xgboost не задан, по умолчанию 0).
