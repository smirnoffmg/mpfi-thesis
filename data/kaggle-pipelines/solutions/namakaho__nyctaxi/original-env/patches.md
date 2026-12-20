# Правки ноутбука namakaho/nyctaxi для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, LightGBM 4.7.0).
Два файла правок, каждый полный: `patches.json` — запуск с seed автора (0), `patches-noise.json` — шумовой запуск.
Пути записаны через заполнитель `/work/`; он заменяется один раз на выходе `tools/to_script.py`.

- Ввод: `../input/train.csv` (ячейка 2, оба чтения: `nrows=5000000` и `nrows=5000` для графиков) →
  `/work/train_part.csv`, обучающая часть общего разбиения (20.10/2, 80 000 строк); `../input/test.csv`
  (ячейки 42 и 51) → `/work/test_part.csv`, отложенная часть без цели (20 000 строк). Ограничение
  `nrows=5000000` оставлено как есть: на нашей части оно берёт все строки.
- Вывод: `taxi_prediction.csv` (ячейка 51) → `/work/seed_a/taxi_prediction.csv`, в шумовом файле
  `/work/seed_b/taxi_prediction.csv`.
- Пропущены ячейки только с графиками и выводом на экран, ничего не передающие в посылку: 16, 17 (карты plotly),
  22, 25 (scatter и печать формы), 27, 29, 30, 33 (seaborn), 40 (`plot_importance` и `head`), 48 (pairplot).
  Вместе с ними сняты импорты matplotlib, seaborn, plotly и `offline.init_notebook_mode()` (ячейка 1): ими
  пользуются только пропущенные ячейки. Строки `!pip install lightgbm` и `%matplotlib inline` снимает
  `to_script.py`. Чтение `train_data5k` (ячейка 2) оставлено, хотя нужно только картам.
- Совместимость, каждая после ошибки прогона (smoke-прогон на случайных 10 000 строках обучающей части и
  2000 строках отложенной, `smoke/smoke*.log`):
  - `lgbm.Dataset(..., silent=False)` → без `silent` (ячейка 38): `smoke1.log:35`
    `TypeError: Dataset.__init__() got an unexpected keyword argument 'silent'` (LightGBM 4 убрал параметр);
  - `early_stopping_rounds=500, verbose_eval=500` → `callbacks=[lgbm.early_stopping(500), lgbm.log_evaluation(500)]`
    (ячейка 38): `smoke2.log:35` `TypeError: train() got an unexpected keyword argument 'early_stopping_rounds'`;
  - `test_data.ix[:, [...]]` → `test_data.loc[:, [...]]` (ячейка 49, выбор колонок по именам): `smoke3.log:67`
    `AttributeError: 'DataFrame' object has no attribute 'ix'`.
- Потоки: автор сам ставит `'nthread': 4` в параметры LightGBM; других многопоточных шагов нет, правка не нужна.
  smoke: real 5,47 с, user 5,87 с.
- `inplace=True` в ноутбуке нет; перебора множеств строк нет.
- Шумовой запуск (`patches-noise.json`): `'seed':0` → `'seed':1` в `params` (ячейка 38). `random_state=42`
  у `train_test_split` (ячейка 38) — seed автора на разбиении, не меняется.
