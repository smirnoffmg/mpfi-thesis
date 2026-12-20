# Правки ноутбука nikitpatel/random-grid-bayes-search-cv-for-xgb для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, xgboost 3.4.1,
scikit-optimize 0.10.2). `patches.json` — запуск с seed автора, `patches-noise.json` — шумовой запуск; оба файла
полные, пути через плейсхолдер `/work/`. Ни одна ячейка не пропущена: обе ранние подборки (RandomizedSearchCV,
ячейки 26–31, и GridSearchCV, ячейки 34–38) и их посылки `xgb.csv`, `xgb1.csv` выполняются, как у автора
(посылки и csv результатов пишутся в текущую папку запуска).

Ввод и вывод:

- `../input/train.csv`, `test.csv` → `/work/train_part.csv`, `/work/test_part.csv` (обучающая и отложенная части по
  домохозяйствам, 20.10/9); `os.listdir("../input")` → `/work/`.
- `../input/sample_submission.csv` (ячейки 31, 38, 47) → `/work/sample_submission.csv`; его строит
  `make_inputs.py WORKDIR` из `test_part.csv`: Id отложенной части в её порядке, Target 4, как в файле Kaggle.
- Последняя посылка `xgb2.csv` (ячейка 47) → `/work/out/xgb2.csv`, `float_format='%.17g'`.

Ограничение потоков (до первого запуска, не по ошибке): в ячейке 34 `nthread=4` → `nthread=1` — GridSearchCV
автора идёт в 4 процесса joblib, вместе было бы 16 потоков. Остальное у автора уже в пределах 4: ячейка 26
`nthread=1` при `n_jobs=4`, ячейка 42 `n_jobs=1` у бустера при `n_jobs=3` у поиска. user/real полного запуска с
seed автора 327,49 / 107,49 с = 3,0, шумового 333,70 / 117,17 = 2,8: вложенных пулов сверх 4 нет.

Совместимость, каждая — после ошибки в запуске оригинала:

- `pd.set_option('future.infer_string', False)` после импорта pandas (ячейка 0): строки как `object`, как их читал
  pandas 2018 года. Ошибка (smoke1.log, ячейка 10, `x[i] = val`):
  `TypeError: Invalid value '8.0' for dtype 'str'. Value should be a string or missing value, got 'float' instead.`
  Адаптер так же переводит строковые колонки в `object`.
- `x = df_all[c].values` → `.values.copy()` (ячейка 10): при Copy-on-Write pandas 3 `.values` — представление только
  для чтения. Ошибка (smoke2.log, та же строка): `ValueError: assignment destination is read-only`. Результат тот же:
  `df_all[c] = x` всё равно записывает массив обратно; `df_all` дальше никто не читает.
- `cv=skf.split(X,y)` → `cv=list(skf.split(X,y))` в ячейках 27 и 36: scikit-learn 1.9 передаёт процессам joblib
  объект, который держит генератор. Ошибка (smoke3.log, ячейка 27, `random_search.fit(X, y)`):
  `TypeError: cannot pickle 'generator' object` → `PicklingError: Could not pickle the task to send it to the workers.`;
  для ячейки 36 та же ошибка проверена отдельным запуском без этой правки (gridcheck.log, `grid.fit(X, y)`).
  Старый scikit-learn сам превращал итерируемый cv в список (`_CVIterableWrapper`), разбиения те же.
- `y = train[target_name].values` → `... - 1`, и `+ 1` к трём `predict` (ячейки 31, 38, 47): xgboost 3 принимает
  классы только 0..3. Ошибка (smoke4.log, ячейка 27): `ValueError: Invalid classes inferred from unique values of `y`.
  Expected: [0 1 2 3], got [1 2 3 4]`. Посылки снова в метках 1–4, как у автора.
- В `status_print` (ячейка 42) первой строкой `if not hasattr(bayes_cv_tuner, "cv_results_"): return None`: в
  scikit-optimize 0.10.2 под scikit-learn 1.9 `cv_results_` появляется только после конца поиска. Ошибка (smoke5.log,
  ячейка 43): `AttributeError: 'BayesSearchCV' object has no attribute 'cv_results_'`. Обратный вызов только печатает
  и пишет csv, возвращает `None` (поиск не останавливает), поэтому на точки поиска и модель правка не влияет; печать
  хода поиска пропадает.

Seed:

- Запуск автора (`patches.json`): seed автора как есть — BayesSearchCV `random_state=42`, бустер без `random_state`
  (seed xgboost по умолчанию 0), StratifiedKFold `random_state=42`; ранние подборки — RandomizedSearchCV
  `random_state=1001`, фолды 42 (их выход в посылку xgb2.csv не попадает).
- Шумовой запуск (`patches-noise.json`): BayesSearchCV `random_state=1`, бустеру ячейки 42 добавлен `random_state=1`;
  фолды и ранние подборки без изменений.
