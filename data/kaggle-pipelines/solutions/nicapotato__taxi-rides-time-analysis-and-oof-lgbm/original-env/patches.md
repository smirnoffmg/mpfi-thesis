# Правки ноутбука nicapotato/taxi-rides-time-analysis-and-oof-lgbm для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, LightGBM 4.7.0).
`patches.json` — запуск автора (seed LightGBM по умолчанию, 05.11 m), `patches-noise.json` — шумовой запуск,
отличается только `'seed': 1` в `lgbm_params`. Пути — заглушка `/work/`.

- Ввод: `../input/train.csv` (nrows 6000000, `index_col="key"`) → `/work/train_part.csv`, `../input/test.csv` →
  `/work/test_part.csv` — обучающая и отложенная части общего разбиения (20.10/2). `nrows` оставлен: на нашей части
  (80000 строк) он ничего не отрезает (05.11 v).
- Вывод: `lgsub.csv` → `/work/out/lgsub.csv`, `float_format='%.17g'` (точное сравнение чисел).
- Ограничение потоков: `'num_threads': 4` в `lgbm_params` ячейки 20 (разрешённая правка, общие 12 ядер). Построение
  бинов `dtrain.construct()` в ячейке 20 идёт без параметров, на потоках OpenMP по умолчанию, как у автора, доли
  секунды; user/real полного прогона 1,6.
- Пропущены ячейки только с графиками и выводом на экран: 1 (закомментированный HTML), 10–16 (графики seaborn и
  matplotlib, функция `time_slicer`); в посылку они ничего не передают. С ними снят импорт seaborn и matplotlib
  (`%matplotlib inline` to_script.py убирает сам). Печать долей и диапазонов времени (ячейки 6, 8) и out-of-fold RMSE
  (ячейка 20) оставлены.
- Совместимость (20.10/7), каждая после ошибки прогона на срезе 10000 строк:
  - `df.pickup_datetime.dt.week` → `df.pickup_datetime.dt.isocalendar().week`: smoke run1.log, строка 14,
    `AttributeError: 'DatetimeProperties' object has no attribute 'week'`;
  - `df.pickup_datetime.dt.weekofyear` → `df.pickup_datetime.dt.isocalendar().week`: smoke run2.log, строка 14,
    `AttributeError: 'DatetimeProperties' object has no attribute 'weekofyear'`.
    pandas 1.1 объявил оба атрибута устаревшими с заменой на `isocalendar().week`, pandas 2.0 их удалил (whatsnew
    1.1.0 и 2.0.0, issue 33595). Тип стал `UInt32` вместо `int64`; LightGBM 4.7 его принимает, значения те же
    (номер недели ISO);
  - `early_stopping_rounds=125, verbose_eval=500` → `callbacks=[lgb.early_stopping(125), lgb.log_evaluation(500)]`:
    smoke run3.log, строка 15, `TypeError: train() got an unexpected keyword argument 'early_stopping_rounds'`
    (LightGBM 4).
- Других правок нет; `inplace=True` в ноутбуке только у `test_df.drop(..., axis=1, inplace=True)` (на таблице, не на
  выбранной колонке — Copy-on-Write его не отключает).
