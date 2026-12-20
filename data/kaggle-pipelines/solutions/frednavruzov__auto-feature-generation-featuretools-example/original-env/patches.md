# Правки ноутбука frednavruzov/auto-feature-generation-featuretools-example для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 2.3.3, scikit-learn 1.9.1, LightGBM 4.7.0,
featuretools 1.31.0, woodwork 0.31.0). pandas 2.x, а не 3: woodwork 0.31.0 на pandas 3.0.6 не работает —
`DataFrame.ww.init` не оставляет схемы, `add_dataframe` падает с `WoodworkNotInitError: Woodwork not initialized
for this DataFrame` (прогон адаптера, 05.11; проверка `df.ww.init(...)` → `df.ww.schema is None`). woodwork 0.31.0
импортирует `pkg_resources`, поэтому в окружении setuptools 80.9.0 (`ModuleNotFoundError: No module named
'pkg_resources'` при импорте featuretools).

Файлы: `patches.json` — запуск автора (сиды LightGBM по умолчанию), `patches-noise.json` — шумовой запуск;
оба полные, пути — заглушка `/work/`.

- Ввод: `../input` → `/work/` (ячейки 2 и 4), `application_train.csv` → `train_part.csv`, `application_test.csv` →
  `test_part.csv` — обучающая и отложенная части общего разбиения (20.10/2). `/work/previous_application.csv` —
  файл соревнования без изменений (ссылка на `dataset/kaggle_data/home-credit-default-risk/data/`); автор читает
  из него первые 90000 строк (ячейка 8), как и адаптер.
- Вывод: посылка в `/work/out/featuretools_example_subm.csv`, `float_format='%.17g'`.
- Потоки: в `params_lgb` добавлено `'num_threads': 4` (у автора LightGBM берёт все ядра). featuretools считает в
  одном процессе (`n_jobs` по умолчанию 1). user/real на полном прогоне 16,70/13,98 = 1,2.
- Ячейки не пропускаются; `ft.list_primitives()`, `es['apps']`, предпросмотр признаков ячейки 25 оставлены.

Совместимость, каждая правка — после ошибки в пробном прогоне оригинала (срез 10000 строк обучения, 2000 отложенных,
в копии для пробы `nrows = 10000`, иначе ячейка 30 берёт метки строк теста: `ValueError: Input y contains NaN`;
в хранимых файлах `nrows = 30000` как у автора):

1. Ячейка 12: `es.entity_from_dataframe(entity_id='apps', ..., variable_types={f: ft.variable_types.Categorical ...})`
   → `es.add_dataframe(dataframe_name='apps', ..., logical_types={f: 'Categorical' ...})` —
   `AttributeError: 'EntitySet' object has no attribute 'entity_from_dataframe'` (run1, run.py строка 125).
2. Ячейка 14: то же для `prev_apps` — та же ошибка (run2, run.py строка 145).
3. Ячейка 17: `ft.Relationship(es['apps']['SK_ID_CURR'], es['prev_apps']['SK_ID_CURR'])` →
   `ft.Relationship(es, 'apps', 'SK_ID_CURR', 'prev_apps', 'SK_ID_CURR')` — `TypeError: Relationship.__init__() missing
   3 required positional arguments` (run3, строка 158).
4. Ячейка 17: `es.add_relationship(r)` → `es.add_relationship(relationship=r)` — `KeyError: 'DataFrame <Relationship:
   prev_apps.SK_ID_CURR -> apps.SK_ID_CURR> does not exist in application_data'` (run4, строка 164; первый
   позиционный аргумент в featuretools 1.x — имя родительской таблицы).
5. Ячейки 25 и 26: `target_entity="apps"` → `target_dataframe_name="apps"` — `TypeError: dfs() got an unexpected
   keyword argument 'target_entity'` (run5, строка 195; переименование из руководства featuretools «Transitioning to
   Featuretools Version 1.0»).
6. Ячейка 28: `StratifiedKFold(5, random_state=42)` → `StratifiedKFold(5)` — `ValueError: Setting a random_state has
   no effect since shuffle is False` (run6, строка 258). Без перемешивания `random_state` и в scikit-learn автора
   ничего не менял (по документации; не проверено запуском старой версии).
7. Ячейка 30: `verbose_eval=25` → `callbacks=[lgb.log_evaluation(25)]` — `TypeError: cv() got an unexpected keyword
   argument 'verbose_eval'` (run8, строка 306).
8. Ячейка 31: `cv_results['auc-mean']` → `cv_results['valid auc-mean']` — `KeyError: 'auc-mean'` (run9, строка 316).
9. Ячейка 31: перед `lgb.train` из параметров убирается `early_stopping_round` — `ValueError: For early stopping, at
   least one dataset and eval metric is required for evaluation` (run10, строка 318). У `lgb.train` автора нет
   проверочного набора; LightGBM автора, по-видимому, этот параметр без него не применял (не проверено).

Без ошибки, но с другим поведением (20.10/7, одинаково в адаптере и оригинале, не исправляется): featuretools 1.x
через woodwork делает строковые и FLAG_-колонки типом pandas `category` (41 колонка), поэтому `pd.factorize` ячейки 28
находит ноль `object`-колонок, и LightGBM разбивает эти колонки как категориальные; в featuretools автора (0.x) они,
по-видимому, оставались `object` и шли в LightGBM целыми кодами (не проверено).

Шумовой запуск (`patches-noise.json`): к `params_lgb` добавлены `data_random_seed 2, feature_fraction_seed 3,
bagging_seed 4, drop_seed 5, objective_seed 6, extra_seed 7` — сиды LightGBM по умолчанию плюс 1, как в адаптере
при seed 1. Других случайных шагов нет: фолды без перемешивания, featuretools детерминирован.
