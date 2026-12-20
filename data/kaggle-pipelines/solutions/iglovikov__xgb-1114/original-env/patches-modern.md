# Правки скрипта iglovikov/xgb-1114 для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, xgboost 3.4.1).

- Ввод и вывод: `../input/train.csv`, `test.csv` → обучающая и отложенная части общего разбиения (`train_part.csv`,
  `test_part.csv` в рабочей папке запуска); посылка `sub_v.csv` → `out/sub_v.csv`.
- Совместимость, без изменения логики: `Series.apply(..., 1)` → `Series.apply(...)` (позиционный `convert_dtype`
  удалён в pandas 3, единица попадает в `args` и падает); `drop([...], 1)` → `drop([...], axis=1)` (позиционный `axis`
  удалён в pandas 2); `xgb.train(..., feval=evalerror)` → `custom_metric=evalerror` (xgboost 3 не принимает `feval`;
  без набора `evals` метрика всё равно не считается).
- Потоки: оригинал и адаптер запускаются в два потока (`OMP_NUM_THREADS=2` и `CES_N_JOBS=2`), код не меняется.
- Шум: `RANDOM_STATE = 2016` → 2017 для второго прогона (`patches-noise.json` — те же правки плюс эта).
