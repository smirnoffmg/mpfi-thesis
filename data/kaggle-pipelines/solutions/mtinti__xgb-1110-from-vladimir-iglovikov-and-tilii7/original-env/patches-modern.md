# Правки скрипта mtinti/xgb-1110-from-vladimir-iglovikov-and-tilii7 для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, xgboost 3.4.1).

- Ввод и вывод: `input/train.csv`, `input/test.csv` → обучающая и отложенная части общего разбиения (`train_part.csv`,
  `test_part.csv` в рабочей папке запуска); посылка `sub_v_5_long2.csv` → `out/sub_v_5_long2.csv`; отчёт по фолдам
  `temp_scores.txt` → `other/temp_scores.txt` (не сверяется).
- Совместимость, без изменения логики: `sklearn.cross_validation.KFold(n, n_folds)` →
  `sklearn.model_selection.KFold(n_splits).split(X)` (те же фолды без перемешивания); `drop([...], 1)` →
  `drop([...], axis=1)` (позиционный `axis` удалён в pandas 2); `xgb.train(..., feval=evalerror)` →
  `custom_metric=evalerror` (xgboost 3 не принимает `feval`); `print cv_score` → `print(cv_score)` (скрипт написан
  на Python 2). `model.predict` без ограничения деревьев берёт всю модель — и в xgboost 3.4.1, и в версии автора.
- Потоки: оригинал и адаптер запускаются в четыре потока (`OMP_NUM_THREADS=4` и `CES_N_JOBS=4`), код не меняется.
- Шум: `RANDOM_STATE = 2016` → 2017 для второго прогона (`patches-noise.json` — те же правки плюс эта; фолды без
  перемешивания, другого случайного шага нет).
