# Правки скрипта zhugds/scirpus-extreme-bayes-faron-36312 для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, xgboost 3.4.1).
`patches.json` — прогон с seed автора (6666), `patches-noise.json` — шумовой прогон; оба полные, пути — заглушка
`/work/`.

- Ввод: `directory = '../input/'` (три функции) → `/work/`. Шесть файлов автора собирает `build_inputs.py`
  (`build_inputs.py RAW_DIR WORK_DIR`) из исходных zip соревнования для Id обучающей и отложенной частей
  (`tools/parts.py`), в их порядке, значения — текст исходного файла без изменений. `test_*` — отложенная часть.
  `train_date`/`test_date` — все колонки (по заголовку автор сам выбирает колонки дат, стр. 11–37);
  в `*_categorical` и `*_numeric` — Id и колонки, которые автор читает через `usecols` (и `Response` в
  обучающем), — прочитанное автором от этого не меняется.
- Вывод: вероятности `rawxgbsubmission1.csv` → `/work/seed_a/` (шум: `/work/seed_b/`), их сверяет
  `tools/compare.py`; предсказания на обучении, посылка меток и `xgb.fmap` → `/work/seed_?/extra/`; папки создаёт
  `os.makedirs` в начале скрипта.
- Потоки: в `params` добавлен `nthread = 4` (у автора не задан — все ядра; рядом идут другие прогоны).
- Совместимость, без изменения логики (каждая — после ошибки в прогоне оригинала):
  - `sklearn.cross_validation` → `sklearn.model_selection` (модуль удалён; `StratifiedKFold` не используется);
  - `pd.merge(..., on=columnName, left_index=True)` → без `left_index` (pandas 3: `MergeError`, «on» нельзя вместе
    с `left_index`); автор берёт `.values` в порядке левой таблицы, индекс результата ни на что не влияет;
  - `blindtraindata.loc[:, col] = …`, `testdata.loc[:, col] = …` → `blindtraindata[col] = …`, `testdata[col] = …`
    (pandas 3 не кладёт числа в строковую колонку через `.loc[:, col]`; старый pandas заменял колонку целиком —
    не проверено);
  - `xgb.train(..., feval=mcc_eval)` → `custom_metric=mcc_eval` (xgboost 3 не принимает `feval`); MCC автора зависит
    только от порядка и равенства вероятностей, поэтому преобразование предсказаний ему безразлично;
  - `predict(..., ntree_limit=limit)` → `iteration_range=(0, limit)` (оба вызова; `ntree_limit` удалён);
  - `eval_mcc(train.Response, …)` → `eval_mcc(train.Response.values, …)` (два вызова после обучения: индекс
    `blindtraindata` — нечётные метки, pandas 3 ищет `y_true[idx]` по меткам и падает с `KeyError`; что делал
    pandas 2016 года — не проверено). Влияет только на печать MCC и порог посылки меток, не на вероятности.
- Шумовой прогон: `params['seed'] = 6666` → 6667.
