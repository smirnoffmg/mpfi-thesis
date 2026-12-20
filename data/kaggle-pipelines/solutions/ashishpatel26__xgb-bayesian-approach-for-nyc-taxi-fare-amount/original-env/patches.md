# Правки ноутбука ashishpatel26/xgb-bayesian-approach-for-nyc-taxi-fare-amount для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, xgboost 3.4.1,
geopy 2.5.0, bayesian-optimization 3.4.0, lightgbm 4.7.0). Файлы: `patches.json` — запуск с seed автора,
`patches-noise.json` — шумовой запуск; `build_sample_submission.py WORKDIR` строит `sample_submission.csv`
отложенной части (ключи из `test_part.csv`, константа 11.35, как в образце Kaggle).

- Ввод: `../input/train.csv`, `test.csv` → `/work/train_part.csv`, `/work/test_part.csv` (общее разбиение 20.10/2);
  `nrows=20_00_000` оставлен: в обучающей части 80 000 строк, ограничение ничего не отрезает (05.11 v).
  `../input/sample_submission.csv` → `/work/sample_submission.csv` (строит `build_sample_submission.py`).
  `os.listdir("../input")` → `os.listdir("/work/")`.
- Вывод: `submission.csv` → `/work/out/submission.csv` с `float_format='%.17g'`. Ячейка 50 автора пишет
  предсказание в колонку `Target` рядом с константной `fare_amount` образца (сломанная колонка посылки, 02.11 e);
  сверяется колонка `Target`, логика не тронута.
- Пропущены ячейки только с графиками: 16, 21, 22 (box plot), 48 (важность признаков); вместе с ними сняты
  `import matplotlib.pyplot as plt`, `import seaborn as sns` и `plt.style.use('fivethirtyeight')` (ячейка 1).
  Остальные ячейки разведки (печать долей, `describe`, `info`) оставлены.
- Потоки: `params['nthread'] = 4` после ячейки 46 (xgboost без ограничения берёт все ядра; машину делят три агента).
- Seed (01.11 a): `train_test_split(..., test_size=0.1)` в ячейке 40 без seed → `random_state=0` у запуска автора,
  `random_state=1` у шумового. У xgboost автор seed не задаёт: в запуске автора остаётся seed библиотеки по
  умолчанию (0, 05.11 m), в шумовом добавлен `params['seed'] = 1`.
- Совместимость (20.10/7): `geopy.distance.VincentyDistance` → `geopy.distance.geodesic` в ячейках 27 и 29.
  Ошибка первого смок-прогона (`smoke/run.log`):
  `AttributeError: module 'geopy.distance' has no attribute 'VincentyDistance'` — класс удалён в geopy 2.0.
  geodesic — метод Карни на том же эллипсоиде WGS-84; расстояния Винсенти отличаются на доли миллиметра
  (не проверено запуском: geopy 1.x в этом окружении не ставился).
- Отложенная часть (02.11 e): перед ячейкой 29 четыре координаты `test` заполняются нулём —
  `test[[...]] = test[[...]].fillna(0)`, как автор заполняет `train` (ячейка 11). Ошибка второго смок-прогона:
  `ValueError: Point coordinates must be finite. (nan, nan, 0.0) has been passed as coordinates.` (ячейка 29;
  в отложенной части одна строка без точки высадки; в тесте Kaggle пропусков нет). Та же правка в адаптере.
- `inplace=True` на выбранной колонке (Copy-on-Write) в ноутбуке нет: `drop(..., inplace=True)` в ячейках 28 и 30
  применяется ко всей таблице.
