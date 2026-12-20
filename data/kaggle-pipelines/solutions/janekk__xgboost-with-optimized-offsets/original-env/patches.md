# Правки скрипта janekk/xgboost-with-optimized-offsets для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, NumPy 2.5.3, SciPy 1.18.1, xgboost 3.4.1).
`patches.json` — запуск с seed автора, `patches-noise.json` — шумовой запуск; оба полные, пути — заглушка `/work/`.

- Ввод: `../input/train.csv`, `test.csv` → `/work/train_part.csv`, `/work/test_part.csv` (обучающая и отложенная части
  общего разбиения, `tools/parts.py`). Вывод: `/work/out/xgb_offset_submission.csv`, `float_format='%.17g'`
  (в посылке целые классы, формат на них не влияет).
- Ограничение потоков (до первого пробного запуска, по правилу батча): `params["nthread"] = 4` в `get_params`.
  Пробные запуски: user/real 0,8–1,1, вложенных пулов нет.
- Seed (01.11 a): `np.random.randint` колонки `Split` (строка 57) без seed — перед ней `np.random.seed(0)` в запуске
  автора и `np.random.seed(1)` в шумовом. xgboost автор не сидирует, его seed по умолчанию 0 в запуске автора оставлен
  (05.11 m); в шумовом запуске добавлен `params["seed"] = 1`.
- Совместимость, каждая после ошибки пробного запуска на 2000 строк (`w/smoke2k`):
  1. `from ml_metrics import quadratic_weighted_kappa` → `ModuleNotFoundError: No module named 'ml_metrics'`
     (run1.log, строка 5). ml_metrics 0.1.4 (единственный дистрибутив — sdist) не собирается:
     `error in ml_metrics setup command: use_2to3 is invalid.` (`uv pip install ml_metrics==0.1.4`, Python 3.12).
     Вместо импорта вставлены строки 6–85 файла `ml_metrics/quadratic_weighted_kappa.py` этого sdist без изменений
     (`confusion_matrix`, `histogram`, `quadratic_weighted_kappa`); адаптер содержит те же функции.
  2. `all_data = train.append(test)` → `AttributeError: 'DataFrame' object has no attribute 'append'` (run2.log);
     заменено на `pd.concat([train, test])` (тот же порядок строк и колонок, индекс не сбрасывается, как у `append`).
  3. `model.predict(xgtrain, ntree_limit=model.best_iteration)` → `AttributeError: best_iteration is only defined
     when early stopping is used.` (run3.log); в обоих `predict` (строки 75, 77) аргумент снят: предсказание всеми 250
     деревьями — поведение xgboost 3. Непроверено: какую часть деревьев брал xgboost автора (в 1.x без ранней
     остановки `best_iteration` = номер последнего раунда, `ntree_limit` 249 из 250) — не запускалось.
  4. `offsets[j] = fmin_powell(train_offset, offsets[j])` → `ValueError: setting an array element with a sequence.`
     (run4.log; NumPy 2 не пишет массив из одного элемента в скалярную ячейку) → `.item()` от результата
     (тот же единственный элемент); в адаптере то же.
- Предупреждения без правок: `reg:linear is now deprecated in favor of reg:squarederror` (xgboost 3.4.1 принимает его
  как псевдоним), `Parameters: { "silent" } are not used`.
- Ничего не пропущено: печать параметров и оценки на обучении (строки 69, 76) выполняется как есть.
