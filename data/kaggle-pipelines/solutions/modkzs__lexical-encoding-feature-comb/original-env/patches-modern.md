# Правки скрипта modkzs/lexical-encoding-feature-comb для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, xgboost 3.4.1, scipy 1.18.1).

- Ввод и вывод: `../input/train.csv`, `test.csv` → обучающая и отложенная части общего разбиения (`train_part.csv`,
  `test_part.csv`); `sample_submission.csv` нет — посылка строится из `id` отложенной части в её порядке (тот же порядок,
  что у файла образца), колонка `loss`; запись в `/work/out/xgbsubmission.csv`. При локальном запуске `/work/` заменён
  на рабочий каталог сверки.
- Совместимость: `sklearn.cross_validation.KFold` → `sklearn.model_selection.KFold` (только импорт: при `kfolds = 1`
  ветка фолдов не исполняется и не правилась); `feval` → `custom_metric`; `ntree_limit=best_ntree_limit` →
  `iteration_range=(0, best_iteration + 1)`. `'objective': 'reg:linear'` и `'silent'` оставлены как есть.
- Потоки: оригинал и адаптер запускаются в четыре потока (`OMP_NUM_THREADS=4` и `CES_N_JOBS=4`), код не меняется.
- Шум: `seed` в параметрах xgboost 0 → 1 для второго прогона.
