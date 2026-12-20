# Правки ноутбука salvarezgonz/nyc-taxi-duration-regression-lightgbm-ml-model для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, LightGBM 4.7.0, geopy 2.5.0).

- Ввод: `/kaggle/input/nyc-taxi-trip-duration/train.zip`, `test.zip` → обучающая и отложенная части общего разбиения
  (`tools/parts.py`, каталог `/private/tmp/salvarezgonz-e71/work/`), без `compression='zip'`. В таблице соревнования нет
  `dropoff_datetime` (TRAIN_ONLY), поэтому из `drop` ячейки 23 она убрана; автор её только выбрасывает.
- Вывод: посылка строится из `id` отложенной части вместо `sample_submission.zip` (ячейка 50) и пишется в
  `$E71_OUT/submission.csv` (ячейка 52).
- Пропущены ячейки 5 (pandas_profiling), 9, 11, 17, 19 (печать), 29 (кэш train/test в csv: при первом запуске он только
  пишется), 41 (матрица корреляций); из ячеек 34 и 38 сняты строки графиков, фильтры оставлены.
- Совместимость, без изменения логики: сняты импорты pandas_profiling, matplotlib, seaborn (`%matplotlib inline` снимает
  `to_script.py`); `train["store_and_fwd_flag"].replace({...}, inplace=True)` → присваивание
  `train["store_and_fwd_flag"] = train["store_and_fwd_flag"].replace({...}).infer_objects()`, то же для test: в pandas 3
  (Copy-on-Write) цепочечный `inplace` колонку не меняет, а `replace` больше не приводит результат к int64, как делал
  pandas автора; без правки LightGBM отвергает строковую колонку.
- Шумовой запуск: в `LGBMRegressor` добавлен `random_state=1`. Случайного шага у автора нет (ни бэггинга, ни выборки
  признаков), seed ничего не меняет: оба запуска побитово равны.
