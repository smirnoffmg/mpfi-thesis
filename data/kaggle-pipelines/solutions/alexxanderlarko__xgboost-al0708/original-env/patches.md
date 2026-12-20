# Правки скрипта alexxanderlarko/xgboost-al0708 для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, xgboost 3.4.1).

- Ввод и вывод: `../input/train.csv`, `test.csv` → обучающая и отложенная части общего разбиения
  (`/private/tmp/al0708/work/train_part.csv`, `test_part.csv`, рабочий каталог сверки); посылка
  `xgboost_alo708.csv` → `/private/tmp/al0708/work/out/`.
- Совместимость, без изменения логики: `model.predict(xgtest, ntree_limit=model.best_iteration)` →
  `iteration_range=(0, model.best_iteration)` (оба вызова; `ntree_limit` удалён в xgboost 2, диапазон тот же —
  деревья с 0 по `best_iteration` не включая); `train.append(test)` → `pd.concat([train, test])` (`DataFrame.append`
  удалён в pandas 2). `reg:linear` и `silent` не тронуты: xgboost 3.4.1 принимает `reg:linear` как псевдоним
  `reg:squarederror` (с предупреждением), `silent` игнорирует.
- Пропусков нет: скрипт выполняется целиком.
- Потоки: оригинал запускается с `OMP_NUM_THREADS=4`, адаптер с `CES_N_JOBS=4`, код не меняется.
- Шум (`patches-noise.json`): в `params` добавлен `params["seed"] = 1` (у автора seed xgboost не задан, по умолчанию 0).
