# Правки ноутбука yohanb/categorical-features-encoding-xgb-0-554 для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, xgboost 3.4.1).

- Ввод: `../input/train.csv`, `test.csv` → обучающая и отложенная части общего разбиения (`/work/`).
- Вывод: после предсказания `y_pred` (ячейка 12) дописана посылка автора из ячейки 16 (у автора закомментирована)
  в `/work/out/subm.csv`, колонки `id`, `y`.
- Пропущены ячейки 5, 13, 15 (графики), 16 (закомментированная посылка, перенесена в ячейку 12); сняты импорты
  matplotlib, seaborn и `IPython.display` и вызов `show_dataframe(df_new, 5)` — только показ таблицы.
- Совместимость (каждая показана ошибкой прогона):
  - `train[c].dtype == 'object'` дополнено `pd.api.types.is_string_dtype(train[c])`: pandas 3 читает строки
    типом `str`, список `cat_cols` выходил пустым, и `xgb.DMatrix` падал на строковых колонках
    (`ValueError: DataFrame.dtypes for data must be int, float, bool or category`).
  - `xgb.cv(..., feval=the_metric)` → `custom_metric=the_metric`: в xgboost 3 у `cv` нет `feval`
    (`TypeError: cv() got an unexpected keyword argument 'feval'`); для `reg:linear` метрика получает те же
    значения (тождественная связь).
- Потоки: в `xgb_params` добавлен `'nthread': 4` (в обоих файлах правок), чтобы не занимать все ядра.
- Шум: автор seed не задаёт; бустер (`seed`) и фолды `xgb.cv` (`seed`) берут значение xgboost по умолчанию 0,
  это запуск автора (`patches.json`) и он же адаптер с seed 0. Шумовой запуск (`patches-noise.json`): `'seed': 1`
  в `xgb_params` и `seed=1` в `xgb.cv`.
- Поведение текущего xgboost, не правка: `xgb.cv` останавливается по последней метрике списка. В xgboost
  0.60–0.90 `aggcv` сортировал метрики по имени (`test-r2` перед `test-rmse`), и остановка шла по `test-rmse`;
  с 1.0.0 порядок исходный (`rmse`, затем метрика автора `r2`), остановка идёт по `test-r2`, которую xgboost
  минимизирует (r2 нет в списке максимизируемых), поэтому `num_boost_rounds=1`. Сверено по исходникам
  `python-package/xgboost/training.py` и `callback.py` тегов v0.60, v0.72, v0.90, v1.0.0; старую версию
  не запускали.
