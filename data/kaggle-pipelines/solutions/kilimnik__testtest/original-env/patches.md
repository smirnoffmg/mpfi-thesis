# Правки скрипта kilimnik/testtest для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, numpy 2.5.3, scipy 1.18.1, xgboost 3.4.1).
`patches.json` — запуск с seed автора (xgboost по умолчанию, seed 0), `patches-noise.json` — шумовой запуск;
файлы совпадают, кроме одной строки `params["seed"] = 1`.

- Ввод: `../input/train.csv`, `test.csv` → `/work/train_part.csv`, `/work/test_part.csv` (обучающая и отложенная
  части общего разбиения 20.10/2). Вывод: `/work/out/xgb_offset_submission.csv`.
- Совместимость, без изменения логики:
  - `from ml_metrics import quadratic_weighted_kappa` заменён текстом `confusion_matrix`, `histogram` и
    `quadratic_weighted_kappa` из `ml_metrics/quadratic_weighted_kappa.py` пакета ml_metrics 0.1.4 (sdist PyPI,
    sha256 cfd202d462cd5497f242afaa4b53b443db38ac8ce682204df9c865c8340bd95b) без изменений: пакет не собирается
    под Python 3.12 (`error in ml_metrics setup command: use_2to3 is invalid`).
  - `train.append(test)` → `pd.concat([train, test], sort=True)`: `DataFrame.append` удалён в pandas 2; pandas 2015 года
    сортировал объединение несовпадающих колонок (у test нет `Response`) — не проверено запуском.
  - `learning_rates=eta_list` → `callbacks=[LearningRateScheduler(lambda i: eta_list[min(i + 1, 699)])]`: аргумент
    убран из `xgb.train`; колбэк ставит шаг после раунда (`after_iteration`, xgboost 3.4.1, `callback.py`), старый
    аргумент — до раунда, поэтому индекс сдвинут на один, и раунд i по-прежнему идёт с `eta_list[i]` (поведение
    старого аргумента — по памяти о xgboost 0.6, не проверено запуском).
  - `ntree_limit=model.best_iteration` (два раза) → `iteration_range=(0, xgb_num_rounds - 1)`: `ntree_limit` убран в
    xgboost 2, а `best_iteration` без ранней остановки в 3.4.1 бросает `AttributeError`; xgboost 0.6–1.x ставил его в
    последний раунд (699), то есть предсказание по первым 699 деревьям из 700 — не проверено запуском.
  - `offsets[j] = fmin_powell(...)` → `fmin_powell(...).item()`: numpy 2 не кладёт массив из одного элемента в
    элемент массива (`ValueError: setting an array element with a sequence`, проверено на 2000 строках).
  - `params["nthread"] = 4`: число ядер, на которых идёт адаптер (`CES_N_JOBS=4`); автор потоков не задаёт.
- Предупреждения xgboost 3.4.1 (`reg:linear is now deprecated`, `{ "silent" } are not used`) оставлены: на модель они
  не влияют.
- Шум: автор seed не задаёт, xgboost берёт seed 0 (`colsample_bytree` 0.67 от него зависит); шумовой запуск —
  `params["seed"] = 1`.
