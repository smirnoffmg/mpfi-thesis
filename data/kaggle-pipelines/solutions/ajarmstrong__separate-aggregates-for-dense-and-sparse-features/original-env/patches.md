# Правки ноутбука ajarmstrong/separate-aggregates-for-dense-and-sparse-features для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, xgboost 3.4.1).

- Ввод: `../input/train.csv`, `test.csv` → обучающая и отложенная части общего разбиения (`/work/train_part.csv`,
  `/work/test_part.csv`).
- Вывод: посылка в `/work/out/sub_XGB_Aggregate_v2.csv`; `sample_submission.csv` нашей отложенной части нет, поэтому
  таблица посылки строится из `test_ID` (ячейка 19) — те же строки в том же порядке.
- Пропущенных ячеек нет.
- Совместимость, без изменения логики: снят импорт `sklearn.externals.joblib` (удалён из scikit-learn, в ноутбуке не
  используется); `predict(..., ntree_limit=model_xgb.best_ntree_limit)` → `iteration_range=(0, best_iteration + 1)`
  (xgboost 2+ убрал оба имени; деревья те же). `reg:linear` и `silent` оставлены: xgboost 3.4.1 принимает
  `reg:linear` как `reg:squarederror` с предупреждением, `silent` игнорирует; `random_state` в параметрах `xgb.train`
  он читает как `seed` (проверено: 42 и 43 дают разные модели).
- Запуск ограничен четырьмя потоками через `OMP_NUM_THREADS=4` (окружение, не код).
- Шумовой запуск (`patches-noise.json`): те же правки и `'random_state': 42` → `43`. Разбиение для ранней остановки
  (`random_state=40`) в обоих запусках авторское.
