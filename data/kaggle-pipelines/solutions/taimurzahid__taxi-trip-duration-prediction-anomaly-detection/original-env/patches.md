# Правки ноутбука taimurzahid/taxi-trip-duration-prediction-anomaly-detection для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, xgboost 3.4.1,
geopy 2.5.0, prophet 1.5.0). Файлы: `patches.json` — запуск с seed автора (в `/work/seed_a/`),
`patches-noise.json` — шумовой запуск (в `/work/seed_b/`), `build_inputs.py WORKDIR` — входные файлы автора,
которых `tools/parts.py` не пишет. Порядок: `parts.py` → `build_inputs.py` → `to_script.py` с каждым патчем →
замена `/work/` на рабочий каталог → запуск.

## Ввод и вывод

- Ячейки 4–5: чтение `train.zip`/`test.zip` → `/work/train_part_author.csv` и `/work/test_part.csv`
  (обучающая и отложенная части общего разбиения 20.10/2).
- Ячейка 6: `sample_submission.zip` → `/work/sample_submission.zip` (файл Kaggle, его копирует
  `build_inputs.py`; ноутбук только печатает `info()`).
- Ячейка 76: посылка → `/work/seed_a/submission.csv` (`/work/seed_b/` в шумовом), `float_format='%.17g'`.

## Пропущено (только графики, в посылку ничего не идёт)

Ячейки 15–20, 22, 25, 32, 33, 36, 40; в ячейке 26 снята строка `sns.scatterplot(...)` после фильтра;
вместе с ними сняты импорты `seaborn` и `matplotlib.pyplot` (ими пользуются только эти ячейки).
`fig = m.plot(forecast)` в ячейках 37 и 41 оставлен (matplotlib приходит с prophet), прогноз Prophet считается.

## Ограничение потоков (разрешённая правка совместимости)

`xgb.XGBRegressor()` → `xgb.XGBRegressor(n_jobs=4)` в обоих патчах, до первого пробного прогона; у xgboost
`hist` число потоков на результат не влияет. Пробный и полные прогоны: user/real 0,95–1,0 — вложенных пулов нет.

## Правки после ошибок (журналы пробных прогонов на 10 000 строках обучающей части)

1. `smoke1.log`: `ModuleNotFoundError: No module named 'fbprophet'` → `from prophet import Prophet` и
   `from prophet.plot import ...` (пакет переименован в 1.0; 20.10/7).
2. `smoke2.log`: `ModuleNotFoundError: No module named 'tensorflow'` → сняты четыре импорта
   `tensorflow.keras` (ячейка 1); ни одна ячейка ими не пользуется, сеть в ноутбуке не строится, а ставить
   TensorFlow ради неиспользуемых импортов в окружение адаптера незачем.
3. `smoke3.log`: `KeyError: 'dropoff_datetime'` (ячейка 28) → `build_inputs.py` возвращает в обучающую
   часть столбец только обучающей таблицы (12.10/12) из `train.zip` Kaggle по `id`. Модели он не нужен:
   ячейка 28 переводит его в дату, ячейка 66 его отбрасывает. Это не REVIEW (столбец нужен только чтобы
   оригинал запустился).
4. `smoke4.log`: `KeyError: "['pickup_cluster_2', 'dropoff_cluster_2', 'passenger_count_9'] not in index"`
   (ячейка 72) → `X_test[[...]]` → `X_test.reindex(fill_value=0, columns=[...])` с тем же списком автора.
   Отложенная часть не содержит части категорий (02.11 e); недостающий столбец получает 0, как автор сам
   ставит 0 в ячейке 65 для столбцов, которых не было в тесте Kaggle.
5. `smoke5.log`: `ValueError: Feature shape mismatch, expected: 21, got 25` (ячейка 73) → перед
   `reg.fit` (ячейка 68) `X = X.reindex(fill_value=0, columns=[...])` с тем же списком ячейки 72: в нашей
   обучающей части нет пассажиров 7–9 (02.11 e). Нулевой столбец в xgboost не даёт разбиений.

Обе правки 4–5 повторены в адаптере (`COLUMNS`, `reindex`).

## Seed

- Запуск автора: `IsolationForest(random_state = 42)`, оба `KMeans(random_state=42)`, xgboost со своим seed
  по умолчанию (0) — как у автора.
- Шумовой запуск: 42 → 43 у IsolationForest и обоих KMeans, `XGBRegressor(n_jobs=4, random_state=43)`.
- Prophet (ячейки 37, 41) не засевается: его прогноз в посылку не идёт (05.11 p); расчёт сохранён.

## Что осталось как у автора

- Ячейка 29 записывает в `test` даты из `train` (по индексу); до модели они не доходят.
- Ячейка 65 ставит 0 в `dropoff_cluster_4`, `passenger_count_7`, `passenger_count_8` теста безусловно; на
  нашей отложенной части в кластере высадки 4 лежат 4854 из 20 000 строк, их столбец обнуляется (04.11 j,
  05.11 v; см. check.json).
- `m.plot` запускается без дисплея (backend matplotlib по умолчанию); ошибок нет.
