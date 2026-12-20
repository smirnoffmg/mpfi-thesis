# Правки ноутбука option12/simple-scikitlearn-for-allstate для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, xgboost 3.4.1).

- Ввод и вывод: скрипт запускается из `seed_a/` (`seed_b/`) рабочей папки; `datadir="../input/"` → `"../"`,
  `train.csv`, `test.csv` → `train_part.csv`, `test_part.csv` (обучающая и отложенная части); `ls ../input` → `ls ..`.
  Посылка XGBoost (ячейка 28, `result_submission_xgb.csv`) пишется, как у автора, в текущую папку; суммарная
  посылка линейной регрессии и леса (ячейка 27) уходит в `../result_submission_sum.csv`, чтобы в папке запуска
  лежала одна сверяемая посылка.
- Пропущены ячейки 8 (гистограмма), 20–21 (XGBoost на валидационном разбиении: только печать MAE, посылка его не
  использует) и 30–32 (попытка стэкинга: ячейка 32 подаёт бустеру, обученному на 131 признаке, матрицу из одной
  колонки предсказаний и перезаписала бы `result_submission_xgb.csv`; переносится XGBoost ячейки 28, который автор
  назвал лучшим).
- Совместимость: `sklearn.cross_validation`, `sklearn.grid_search` → `sklearn.model_selection`; снят импорт
  matplotlib, `IPython.display.display` заменён пустой функцией (только вывод на экран); позиционный `axis` в
  `drop(..., 1)` → `axis=1` (pandas 3 его не принимает). `'reg:linear'` и `'silent'` оставлены: xgboost 3.4.1
  принимает `reg:linear` как `reg:squarederror` (с предупреждением) и игнорирует `silent`.
- Потоки: оригинал и адаптер запускаются в два потока (`OMP_NUM_THREADS=2` и `CES_N_JOBS=2`), код не меняется.
- Шум: `'seed': 0` → `'seed': 1` в `xgb_params` для второго прогона; seed фолдов `xgb.cv` (42) не меняется.
