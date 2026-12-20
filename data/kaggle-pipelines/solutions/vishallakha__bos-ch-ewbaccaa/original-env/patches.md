# Правки скрипта vishallakha/bos-ch-ewbaccaa для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, xgboost 3.4.1).
Файлы правок: `patches.json` (прогон автора, seed 0) и `patches-noise.json` (шумовой прогон); оба полные,
пути — заглушка `/work/`. Номера строк — строки `original/bos-ch-ewbaccaa.py`.

## Ввод и вывод

- `build_inputs.py WORKDIR KAGGLE_DATA_DIR` собирает шесть входных файлов автора из `train_part.csv` и
  `test_part.csv` (`tools/parts.py`): строки `train_numeric`, `train_date`, `train_categorical` соревнования с Id
  обучающей части и отложенной копируются без изменений в `train_*.csv` и `test_*.csv`; у `test_numeric` снято
  последнее поле `Response`, как в тестовых файлах Kaggle.
- `DATA_DIR = "../input/"` (l. 11) и `directory = '../input/'` в `get_date_features` и `get_mindate` (l. 16, 46)
  → `/work/`; промежуточные `train_ex.csv` и `test_ex.csv`, которые автор пишет и читает в текущей папке
  (l. 314, 318, 583, 585), — в `/work/`.
- Три файла меток с порогами 0,2, 0,3, 0,4 (l. 526–536) пишутся в `/work/seed_a/labels/` (`seed_b` в шумовом
  прогоне); после них дописана запись вероятностей `testpredictions/folds` в `/work/seed_a/proba.csv`
  (`float_format='%.17g'`) для сверки по ROC AUC. В начало добавлены `import os` и создание папки вывода.

## Потоки (разрешённая правка)

- `params['nthread'] = 4` после `params['silent'] = True` (l. 445): автор потоки не задавал, xgboost занял бы все
  ядра. В обоих файлах правок. Прогоны: user/real 14,59/17,59 и 15,22/18,40 — вложенных пулов нет.

## Совместимость (20.10/7), каждая после ошибки прогона на срезе 8000 строк (`smoke/run_a.log`)

1. `from sklearn.cross_validation import StratifiedKFold` (l. 5) → `sklearn.model_selection`:
   `ModuleNotFoundError: No module named 'sklearn.cross_validation'` (run_a.py, line 7). Класс не используется.
2. `train["StartTime"] = -1`, `test["StartTime"] = -1` (l. 550–551) → `-1.0`:
   `TypeError: Invalid value '[1222.34 1149.13 ...]' for dtype 'int64'` (run_a.py, line 565, `train.loc[...,
   'StartTime'] = stime_tr`). pandas 3 не повышает тип колонки при записи дробных; старый pandas повышал int64 до
   float64, строки без времени оставались -1 — то же, что даёт -1.0.
3. `to_csv('train_ex.csv', Index=False)` и `to_csv('test_ex.csv', Index=False)` (l. 583, 585) → без `Index=False`:
   `TypeError: NDFrame.to_csv() got an unexpected keyword argument 'Index'` (run_a.py, line 588). Старый pandas
   принимал лишние именованные аргументы и молча их пропускал (не проверено запуском), индекс писался; дальше
   файл читается с `usecols`, индекс не читается.
4. `pd.merge(..., on=columnName, left_index=True)` в `LeaveOneOut` (l. 177–179) → без `left_index=True`:
   `MergeError: Can only pass argument "on" OR "left_index" and "right_index", not a combination of both.`
   (run_a.py, line 177). Слияние `how='left'` по ключу сохраняет порядок левой таблицы; вызывающий код берёт
   `.values`, индекс результата не используется.
5. `blindtraindata.loc[:, col] = ...`, `testdata.loc[:, col] = ...` (l. 416, 419) → `blindtraindata[col] = ...`,
   `testdata[col] = ...`: `TypeError: Invalid value '[0.01395349 ...]' for dtype 'str'` (run_a.py, line 417).
   pandas 3 не меняет тип колонки при присваивании через `.loc[:, col]`; старый pandas заменял колонку
   дробными значениями (не проверено запуском). Значения те же.
6. `feval=mcc_eval` (l. 469) → `custom_metric=mcc_eval`: `TypeError: train() got an unexpected keyword argument
   'feval'` (run_a.py, line 467). При встроенной цели метрика получает вероятности, как и `feval`. xgboost 3
   считает метрику после своей logloss, MCC остаётся последней, и ранняя остановка следит за ней, как у автора.
7. `clf.predict(..., ntree_limit=limit)` (l. 475, 488) → `iteration_range=(0, limit)`:
   `TypeError: Booster.predict() got an unexpected keyword argument 'ntree_limit'` (run_a.py, line 477). При
   `num_parallel_tree` 1 это те же первые `limit` деревьев.
8. `eval_mcc(train.Response, ...)` (l. 477, 496) → `eval_mcc(train.Response.values, ...)`:
   `KeyError: '[2964, 718, ...] not in index'` (run_a.py, line 118 в `eval_mcc`). `y_true[idx]` у Series с
   индексом 1, 3, 5, … — выборка по меткам; старый pandas возвращал для отсутствующих меток NaN без ошибки
   (не проверено запуском), так что напечатанные автором MCC были бы другими. Результат идёт только в печать
   (MCC и `matthews_corrcoef` на обучающих строках), в посылку не попадает. Внутри обучения (`mcc_eval`) метки
   и так массив numpy.

Не правилось: `xgb.DMatrix(..., silent=True)` — аргумент в xgboost 3.4.1 есть; `params['silent']` — только
предупреждение «Parameters: { "silent" } are not used».

## Шумовой прогон (`patches-noise.json`)

- `params['seed'] = i` (l. 463) → `i + 1`: seed 1 вместо 0; вывод в `/work/seed_b/`.
