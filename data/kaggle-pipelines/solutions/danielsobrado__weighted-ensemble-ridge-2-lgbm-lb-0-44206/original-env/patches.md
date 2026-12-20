# Правки скрипта danielsobrado/weighted-ensemble-ridge-2-lgbm-lb-0-44206 для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, LightGBM 4.7.0).
`patches.json` — запуск с seed автора, `patches-noise.json` — шумовой запуск; оба полные, пути — заглушка `/work/`.

- Ввод: `../input/train.tsv` и `../input/test.tsv` → `train_part.csv` и `test_part.csv` (их пишет `tools/parts.py`,
  CSV вместо TSV); в отложенной части `train_id` переименован в `test_id`, как в тестовом файле соревнования.
- Вывод: посылка в `/work/out/`, `float_format='%.17g'`, чтобы запись числа текстом не дала расхождения.
- Совместимость, каждая — после ошибки прогона оригинала на срезе 10 000 строк (логи smoke/run1–run5):
  - `import pyximport; pyximport.install()` снят: `ModuleNotFoundError: No module named 'pyximport'` (run1.log, стр. 5);
    Cython в окружении нет, скрипт ничего не компилирует.
  - `fillna(value='missing', inplace=True)` на пяти колонках (стр. 42–46) заменён присваиванием: pandas 3 при
    copy-on-write печатает `ChainedAssignmentError: ... Such inplace method never works to update the original
    DataFrame` (run2.log, стр. 1, 8, 15, 22, 29) и колонку не меняет. На наших данных результат тот же: уровни
    категорий после `split_cat` пропусков не имеют, пропуски бренда `cutting` всё равно делает 'missing', в
    `item_description` пропусков нет (0 из 100 000 строк).
  - `pd.get_dummies(..., sparse=True).values` → `sparse=False` и `.astype(float)`: `ValueError: fill_value must be a
    valid value for the SparseDtype.subtype` (run2.log, стр. 75); числа те же, 0 и 1.
  - у `Ridge` снят `normalize=False`: `TypeError: Ridge.__init__() got an unexpected keyword argument 'normalize'`
    (run3.log, стр. 20); у автора — значение по умолчанию.
  - `lgb.Dataset(..., max_bin=8192)` → `params={'max_bin': 8192}` во всех четырёх наборах: `TypeError:
    Dataset.__init__() got an unexpected keyword argument 'max_bin'` (run4.log, стр. 22; ключ удалён из конструктора,
    остальные три вызова упали бы на той же строке).
  - `early_stopping_rounds=250, verbose_eval=1000` → `callbacks=[lgb.early_stopping(250), lgb.log_evaluation(1000)]`
    в обоих `lgb.train`: `TypeError: train() got an unexpected keyword argument 'early_stopping_rounds'` (run5.log,
    стр. 22). LightGBM 4.7 при остановке пропускает обучающий набор из `watchlist` и предсказывает по лучшей итерации;
    как это делала версия автора (2017), не проверено.
- Потоки: автор сам задал `nthread: 4` обоим LightGBM; Ridge (`sparse_cg`) и векторизаторы однопоточные.
  user/real 1,1 на срезе 10 000 строк и 1,95 на полном прогоне — вложенных пулов нет.
- Шумовой запуск (`patches-noise.json`): `data_random_seed` 1 → 2 и 2 → 3, остальные seed LightGBM, которые автор
  оставил по умолчанию, +1 (`feature_fraction_seed` 3, `bagging_seed` 4, `drop_seed` 5, `objective_seed` 6,
  `extra_seed` 7), `Ridge(random_state=101)` → 102; больше ничего. Тот же сдвиг на seed прогона делает адаптер.
