# Правки скрипта scirpus/loo-template-for-low-memory для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, xgboost 3.4.1).
`patches.json` — прогон автора (seed 0), `patches-noise.json` — шумовой прогон; оба полные, пути через `/work/`.

## Ввод и вывод

- Ввод: `directory = '../input/'` → `/work/input/`. Шесть файлов автора (`train_`/`test_` ×
  `categorical`/`date`/`numeric`) собирает `build_inputs.py WORKDIR` из `train_part.csv` и `test_part.csv`
  (`tools/parts.py`): Id и колонки рамки из соответствующего файла Bosch в порядке файла, `Response` последней
  в `train_numeric`, как у Kaggle. Чтение кусками по 50000 строк сохранено.
- Вывод: три файла автора и `xgb.fmap` → `/work/out_a/` (`/work/out_b/` в шумовом прогоне); добавлен
  `/work/seed_a/proba.csv` (`seed_b`) — Id и `testpredictions/folds` с `float_format='%.17g'` для сверки по AUC.

## Ограничение потоков (разрешённая правка)

- `params['nthread'] = 4` после `params['silent'] = True`: автор оставлял xgboost все ядра. Внесено до
  первого прогона. На полных прогонах user/real = 5.37/5.65 и 5.43/5.69 — вложенных пулов нет.

## Совместимость (20.10/7), каждая после ошибки прогона на срезе 10000 строк

1. `from sklearn.cross_validation import StratifiedKFold` → `sklearn.model_selection` (импорт не используется):
   `ModuleNotFoundError: No module named 'sklearn.cross_validation'` (run_a.py, line 5).
2. `pd.merge(..., on=columnName, left_index=True)` → без `left_index=True`:
   `pandas.errors.MergeError: Can only pass argument "on" OR "left_index" and "right_index", not a combination of both.`
   (run_a.py, line 80, в LeaveOneOut). Старый pandas при заданном `on` строил ключи по `on`, а `left_index`
   влиял только на индекс результата; значения левого соединения в порядке левой таблицы те же, и автор берёт
   `.values` (по коду pandas того времени, не запускалось — не проверено).
3. `blindtraindata.loc[:, col] = ...` и `testdata.loc[:, col] = ...` → `blindtraindata[col] = ...`,
   `testdata[col] = ...`: `TypeError: Invalid value '[0.00772201 ...]' for dtype 'str'` (run_a.py, line 165);
   строка с `testdata` даёт ту же ошибку, проверено отдельным прогоном без её правки. pandas 3 хранит
   категориальные колонки как str и не пишет в них числа; pandas 2016 года при присваивании всей колонки через
   `.loc[:, col]` заменял колонку (float) — иначе тогдашний xgboost не принял бы матрицу (не проверено).
4. `feval=mcc_eval` → `custom_metric=mcc_eval`: `TypeError: train() got an unexpected keyword argument 'feval'`
   (run_a.py, line 210). По документации xgboost (Context7, custom_metric_obj.rst) `custom_metric` при
   встроенной цели получает преобразованные вероятности, как `feval`. Остановка идёт по последней метрике —
   `val-MCC` в логе.
5. `clf.predict(..., ntree_limit=limit)` → `iteration_range=(0, limit)` в двух строках:
   `TypeError: Booster.predict() got an unexpected keyword argument 'ntree_limit'` (run_a.py, line 220; строка
   с `dtest` — line 233, проверено отдельным прогоном).
6. В `eval_mcc` `y_true[idx]` → `y_true.reindex(idx).values` для Series: `KeyError: '[1952, 2806, ...] not in index'`
   (run_a.py, line 222, `eval_mcc(train.Response, predictions, True)`). Индекс `blindtraindata` — нечётные
   номера строк; старый pandas на целочисленном индексе брал `Series[int array]` по меткам через `reindex`
   (отсутствующие → NaN), новый бросает KeyError. Вызовы с Series только печатают MCC и порог (печатается
   «mcc» больше 1 — так и у автора на старом pandas, не проверено); в посылку не идут. В `mcc_eval` (ранняя
   остановка) приходит numpy-массив, правка его не касается.

## Не пропущено

Ячеек графиков нет; вычисления не удалялись. `xgbsubmission1.csv` (метки по порогу 0.08) пишется, как у
автора; сверка идёт по вероятностям за ним (05.11 x).

## Шум

`params['seed'] = i` → `i + 1` (seed 1 вместо 0) в `patches-noise.json`; пути вывода `out_b`, `seed_b`.
