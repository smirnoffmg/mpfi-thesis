# Правки ноутбука rshally/porto-xgb-lgb-kfold-lb-0-282 для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, xgboost 3.4.1,
LightGBM 4.7.0), `OMP_NUM_THREADS=1`, как адаптер с `CES_N_JOBS=1`.

- Ввод: `../input/train.csv`, `test.csv` → обучающая и отложенная части общего разбиения (`tools/parts.py`),
  `na_values=-1` оставлено.
- Вывод: `sub10.csv` пишется в каталог запуска, `float_format='%.5f'` → `'%.10f'`: при пяти знаках метки по доле
  класса решались бы порядком строк среди равных округлённых счётов.
- Ячейки не пропущены.
- Совместимость, без изменения логики: `np.float` → `float` (удалён в numpy 1.24); `StratifiedKFold(..., random_state=0)`
  и `random_state=1` без `shuffle` → без `random_state` (scikit-learn теперь отвергает, раньше он ни на что не влиял);
  xgboost: список наблюдения передан как `evals=`, `feval` → `custom_metric`, `ntree_limit=best_ntree_limit+50` →
  `iteration_range=(0, min(best_iteration+1+50, num_boosted_rounds()))` (старый xgboost при ntree_limit больше числа
  деревьев брал все деревья, новый отвергает диапазон); LightGBM: `verbose_eval`, `early_stopping_rounds` → callbacks
  `log_evaluation(100)`, `early_stopping(100)`.
- Шумовой запуск: в оба словаря `params` добавлен `'seed': 1`.
