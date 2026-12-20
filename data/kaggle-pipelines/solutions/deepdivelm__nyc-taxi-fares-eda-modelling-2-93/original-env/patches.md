# Правки ноутбука deepdivelm/nyc-taxi-fares-eda-modelling-2-93 для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, LightGBM 4.7.0,
pyproj 3.8.0). `patches.json` — прогон с seed автора, `patches-noise.json` — шумовой прогон; оба полные.

- Ввод и вывод: `TRAIN_PATH`, `TEST_PATH` → `/work/train_part.csv`, `/work/test_part.csv` (обучающая и
  отложенная части общего разбиения 20.10/2; `load_df` автора читает из файла все 80 000 строк одним
  куском); посылка ячейки 71 → `/work/out/submission.csv`.
- Пропущены ячейки только с графиками и показом: 6 (pandas_profiling) и 8 (показ строк из ячейки 6), 19 и 66
  (важность признаков LightGBM), 28, 30, 32, 37, 39, 43, 45, 47, 49, 51, 53, 54, 56, 58 (графики разведки).
  Вместе с ними сняты импорты `pandas_profiling`, `seaborn`, `matplotlib.pyplot` (нужны только этим
  ячейкам). Оставлены все вычисления, включая базовые модели ячеек 15–22, кадр разведки ячейки 27, печати
  33, 35, 41 и линейную регрессию ячейки 63.
- Потоки: `'num_threads': 4` в параметрах LightGBM ячеек 18 и 65 (разрешённая правка: процессор делят три
  агента; адаптер обучает LightGBM на тех же 4 потоках). KNN и линейная регрессия автора однопоточны.
- Совместимость (20.10/7), каждая — после ошибки в пробном прогоне на срезе 10 000 строк обучающей части:
  - `lgbm.Dataset(..., silent=True)` → без `silent`. Ошибка: `TypeError: Dataset.__init__() got an
    unexpected keyword argument 'silent'` (run.py, строка 110, ячейка 14 `lgbm_model`).
  - `lgbm.train(..., verbose_eval=100)` → `callbacks=[lgbm.log_evaluation(100)]`. Ошибка: `TypeError:
    train() got an unexpected keyword argument 'verbose_eval'` (run.py, строка 112).
- Поведение на нашей отложенной части (02.11 e), та же правка в адаптере: в тесте автора пропусков не было,
  у одной строки отложенной части нет координат высадки. Поиск ставки по бину направления падает:
  `KeyError: nan` (run.py, строка 302, ячейка 62:
  `test['adj_dist'] = [fares_by_direction[i] for i in test.direction_bucket]...`). Правка:
  `test = modelling_features(test)` → `test = modelling_features(test.fillna(0))` — пропуск заполняется 0,
  кодом пропавшего места в самих данных; на границы фильтра ячейки 62 это не влияет (min/max координат
  отложенной части те же).
- Шумовой прогон (`patches-noise.json`): в параметры LightGBM ячейки 65 добавлен `'seed': 1`. У автора
  LightGBM без seed (seed библиотеки по умолчанию); без бэггинга и отбора признаков и при числе строк
  меньше `bin_construct_sample_cnt` (200 000) seed ничего не меняет: оба прогона дали одинаковую посылку.
  Разбиение `train_test_split(..., random_state=0)` автор зафиксировал сам, оно не меняется.
