# Правки ноутбука hyunhp/eda-baseline-model-by-aiswarya для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1).
`patches.json` — прогон с seed автора, `patches-noise.json` — шумовой прогон; оба полные, пути через `/work/`.

- Ввод: ячейка 2 читала `train.zip` и `test.zip`; теперь `/work/train_input.csv` и `/work/test_part.csv`.
  `train_input.csv` строит `build_train_input.py` из `train_part.csv` (tools/parts.py): рамка соревнования
  убирает `dropoff_datetime` (колонка только обучающей таблицы Kaggle, 12.10/12), а ячейки 4 и 12 автора её
  разбирают. Колонка восстановлена как `pickup_datetime + trip_duration` секунд (так Kaggle определяет
  `trip_duration`) в формате Kaggle. Признаки из неё (ячейки 12, 18, 71) автор отбрасывает в ячейке 78 до
  модели: колонка нужна только чтобы оригинал работал, в модель она не попадает.
- Вывод: обе посылки (линейная регрессия, ячейка 92; лес, ячейка 97) пишутся в `/work/out/`
  (`/work/out-noise/` в шумовом прогоне); сверяется посылка леса — последняя (21.10/1).
  Промежуточные `input_training.csv`/`input_testing.csv` (ячейка 83) пишутся в текущий каталог, как у автора.
- Ограничение потоков: в ячейку 1 добавлено `threadpool_limits(4)` (KMeans и BLAS линейной регрессии иначе
  берут все ядра; лес автора и так однопоточный, `n_jobs` не задан). Проверка на дымовом прогоне
  (10000 строк обучения): user 2,54 с при real 2,55 с; на полном прогоне user 8,02 при real 8,18.
- Пропущены ячейки, которые только рисуют или показывают и ничего не дают посылке: 6, 7, 8 (вывод пропусков),
  20, 23, 30, 39, 40, 42, 45, 47, 49, 51, 53, 59, 61, 64, 68, 69, 74 (графики), 26–29, 32–34, 36–37 (таблицы
  и карты folium для тепловых карт). Из ячейки 66 убраны строки рисунка после предсказания соседств
  (`city_long_border` … `plt.xlim`), из ячейки 71 — две строки графика после расчёта `avg_speed_kph`
  (сам расчёт оставлен: ячейка 78 удаляет эту колонку). Вместе с ними сняты импорты, нужные только графикам:
  `matplotlib.pyplot`, `seaborn`, `folium`, `folium.plugins.HeatMap`, `matplotlib.dates`, `matplotlib as mpl`,
  и строка `plt.style.use('fivethirtyeight')`. Модели (линейная регрессия и лес), их оценки и обе посылки
  оставлены.
- Совместимость (каждая — после ошибки прогона оригинала):
  - `pd.set_option('display.max_colwidth', -1)` → `None`. Дымовой прогон 1 (smoke1.log, строка 11 скрипта):
    `ValueError: Value must be a nonnegative integer or None`. Опция только для показа.
  - `if train_df[col].dtype == 'object':` дополнено `or pd.api.types.is_string_dtype(train_df[col])`
    (ячейка 84). Дымовой прогон 2 (smoke2.log, `lm.fit`): `ValueError: could not convert string to float: 'N'`
    — в pandas 3 строки читаются типом `str`, а не `object`, и `store_and_fwd_flag` не кодировался.
    Так же поступил принятый shivamb.
- Поведение текущих версий, не ошибка и без правки (05.11 s): `KMeans(n_clusters = 8, random_state = 0)` в
  scikit-learn ≥ 1.4 делает один старт k-means++ (`n_init='auto'`, по документации scikit-learn, versionchanged
  1.4); в версии автора по умолчанию было 10 стартов (не проверено запуском). Так в оригинале и в адаптере.
- Шумовой прогон: `RandomForestRegressor(n_estimators = 10, random_state = 42)` → `random_state = 43`.
  Seed разбиения `train_test_split(..., random_state = 42)` и `KMeans(random_state = 0)` автор задал сам — они
  не меняются (правило о seed).
