# Правки скрипта zeroblue/xgboost-with-optimized-offsets для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scipy 1.18.1, numpy 2.5.3, xgboost 3.4.1).
Два файла правок, каждый полный: `patches.json` — запуск автора (seed xgboost по умолчанию, 0), `patches-noise.json` —
шумовой запуск (то же плюс `params["seed"] = 1`). Пути — заглушка `/work/`; `/work/out/` — папка посылки запуска.

- Ввод: `../input/train.csv`, `test.csv` → обучающая и отложенная части общего разбиения (20.10/2, `tools/parts.py`).
- Вывод: `xgb_offset_submission.csv` → `/work/out/xgb_offset_submission.csv`, `float_format='%.17g'` (метки целые).
- Потоки: `params["nthread"] = 4` в `get_params` (в обоих файлах; машину делят три агента). Вложенных пулов нет:
  user/real 1,35 и 1,39 на полных запусках оригинала (8,62 и 8,18 с), 0,92 на пробном.
- Совместимость, каждая — после ошибки запуска оригинала:
  - `from ml_metrics import quadratic_weighted_kappa` → три функции модуля `ml_metrics/quadratic_weighted_kappa.py`
    (`confusion_matrix`, `histogram`, `quadratic_weighted_kappa`) вставлены без изменений. Ошибка: в окружении
    адаптера `ml_metrics==0.1.4` не собирается («error in ml_metrics setup command: use_2to3 is invalid», пакет на
    Python 2), запуск — `ModuleNotFoundError: No module named 'ml_metrics'` (строка 5). Источник: sdist
    `ml_metrics-0.1.4.tar.gz` с PyPI, sha256 cfd202d462cd5497f242afaa4b53b443db38ac8ce682204df9c865c8340bd95b,
    файл модуля sha256 236044b63556b5258cf9e76b9c8a6644a7a44bebdc4c51dc007a28b01637de73. Та же копия — в адаптере.
  - `train.append(test)` → `pd.concat([train, test])`: «AttributeError: 'DataFrame' object has no attribute 'append'»
    (строка 51; pandas 2 убрал `append`, порядок строк и индекс те же).
  - `model.predict(xgtrain|xgtest, ntree_limit=model.best_iteration)` → `model.predict(xgtrain|xgtest)`:
    «AttributeError: `best_iteration` is only defined when early stopping is used.» (строки 92, 94; в xgboost 2+ нет
    `ntree_limit`, а `best_iteration` без ранней остановки не задан). Предсказание идёт по всем 720 деревьям; xgboost
    2016 года, вероятно, ставил `best_iteration = 719` и без ранней остановки, и автор предсказывал по 719 деревьям
    (не проверено, старый xgboost не запускался).
  - `offsets[j] = fmin_powell(...)` → `fmin_powell(...).item()`: «ValueError: setting an array element with a
    sequence.» (строка 103; numpy 2 не кладёт массив из одного элемента в элемент массива; значение то же).
- Без правки, только предупреждения: `reg:linear` (xgboost: «deprecated in favor of reg:squarederror», работает как
  она), `silent` («Parameters: { "silent" } are not used»).
- Ничего не пропущено: печать оценок на обучении (строки 93, 105) оставлена.
