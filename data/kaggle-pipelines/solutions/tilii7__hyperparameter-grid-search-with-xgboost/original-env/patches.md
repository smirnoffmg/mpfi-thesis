# Правки ноутбука tilii7/hyperparameter-grid-search-with-xgboost для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, xgboost 3.4.1).
Два файла правок, каждый полный: `patches.json` — запуск с seed автора, `patches-noise.json` — шумовой запуск.

- Ввод: `../input/train.csv`, `test.csv` → `/work/train_part.csv`, `/work/test_part.csv` (обучающая и отложенная
  части общего разбиения 20.10/2).
- Вывод: таблица `cv_results_` (ячейка 11) → `/work/xgb-random-grid-search-results-01-seed_a.csv` (`-seed_b` у шумового
  запуска), вне папки посылки, чтобы `compare.py` видел в ней один csv; посылка (ячейка 13) →
  `/work/seed_a/submission-random-grid-search-xgb-porto-01.csv` (`/work/seed_b/...`).
- Пропущенных ячеек нет: графиков в ноутбуке нет; закомментированный GridSearchCV (ячейка 15) остаётся комментарием.
- Совместимость: `cv=skf.split(X,Y)` → `cv=list(skf.split(X,Y))` в ячейке 9. Ошибка первого smoke-прогона:
  `TypeError: cannot pickle 'generator' object` → `_pickle.PicklingError: Could not pickle the task to send it to the
  workers.` (joblib/loky при `n_jobs=4`). Разбиения те же: тот же `StratifiedKFold(3, shuffle=True, random_state=1001)`
  на тех же X, Y; генератор только материализован в список.
- Ограничение потоков не добавлялось: автор сам задаёт `nthread=1` у XGBClassifier и `n_jobs=4` у поиска
  (smoke на 10 000 строк: user 12,32 с при real 5,31 с; полный прогон: user 43,47 с при real 15,61 с).
- Без ошибки, но с предупреждением: xgboost 3.4 не знает параметра `silent` (`Parameters: { "silent" } are not used.`),
  параметр оставлен как у автора; то же в адаптере.
- Шумовой запуск (`patches-noise.json`): `random_state` поиска 1001 → 1002 и `random_state=1` у XGBClassifier
  (в запуске автора у бустера seed библиотеки по умолчанию, 0; 05.11 m: запуск автора его сохраняет). Seed фолдов 1001
  не меняется ни в одном запуске.
