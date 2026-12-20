# Правки скрипта kagglemrboo/newscr для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, xgboost 3.4.1).
`patches.json` — прогон с seed автора, `patches-noise.json` — шумовой прогон; оба полные, пути через `/work/`.

Порядок воспроизведения: `tools/parts.py kagglemrboo__newscr /work` → `make_inputs.py /work` (шесть входных
файлов автора) → `tools/to_script.py original/newscr.py original.py patches.json` → замена `/work/` на рабочую
папку → запуск; вероятности в `/work/seed_a/proba.csv` (`seed_b` для шумового), посылки автора в `/work/sub_a/`.

## Ввод и вывод

- `../input/` (`DATA_DIR` и `directory` в `get_date_features`, `get_mindate`) → `/work/input/`. Входные файлы строит
  `make_inputs.py`: `train_numeric`/`test_numeric` — колонки общей обучающей и отложенной части (20.10/2),
  `train_date`/`test_date` и `train_categorical`/`test_categorical` — строки файлов Kaggle `train_date` и
  `train_categorical` для тех же Id, все колонки, текст без изменений, в порядке Id.
- Промежуточные `train_ex.csv`, `test_ex.csv` автора — в `/work/`.
- Посылки `resultsToCsv` → `/work/sub_a/` (`sub_b`); перед ними записываются вероятности
  `testpredictions/folds` в `/work/seed_a/proba.csv` (`seed_b`) для сверки по AUC.

## Ограничение потоков

- `params['nthread'] = 4` (у автора xgboost берёт все ядра; машину делят другие прогоны). В обоих файлах правок.
  user/real полного прогона: 14,47 / 18,15 с, вложенных пулов нет.

## Поведение на нашей отложенной части (02.11 e, как в принятом dainq1594)

- StartTime/FinishTime/Duration считались в одном цикле по парам кусков (`zip`) файлов дат обучения и теста
  (строка 409). На Kaggle файлы почти равны (1 183 747 и 1 183 748 строк) и цикл покрывает все строки; у нас
  в тесте 20 000 строк — один кусок по 35 000, `zip` остановился бы после первой пары, и 45 000 из 80 000
  обучающих строк остались бы с -1 (выведено из кода, без прогона). Цикл разделён на два, по файлу каждый,
  как в принятом dainq1594 того же соревнования; так же в адаптере. Правка внесена до первого прогона
  по этому прецеденту, не по ошибке.

## Совместимость (20.10/7, 05.11 t), каждая — после ошибки прогона

| Правка | Ошибка, лог |
| --- | --- |
| `from sklearn.cross_validation import StratifiedKFold` → `sklearn.model_selection` (класс не используется) | `ModuleNotFoundError: No module named 'sklearn.cross_validation'` (smoke1.log, run_a.py:5) |
| `train["StartTime"] = -1` и ещё пять таких → `-1.0`: старый pandas сам повышал int-колонку до float при записи дробных значений; все строки потом перезаписываются | `TypeError: Invalid value '[118.61 974.82 ...]' for dtype 'int64'` (smoke2.log, run_a.py:415) |
| `to_csv(..., Index=False)` → без аргумента: старый `to_csv` принимал `**kwds` и молча игнорировал `Index` (не проверено запуском), индекс записывался; колонки потом читаются по именам | `TypeError: NDFrame.to_csv() got an unexpected keyword argument 'Index'` (smoke3.log, run_a.py:456) |
| `pd.merge(..., on=columnName, left_index=True)` → без `left_index`: при `how='left'` и уникальных ключах справа порядок строк тот же, берутся `.values` | `MergeError: Can only pass argument "on" OR "left_index" and "right_index", not a combination of both.` (smoke4.log, run_a.py:175) |
| `blindtraindata.loc[:, col] = ...`, `testdata.loc[:, col] = ...` → `df[col] = ...`: старый pandas заменял колонку целиком вместе с типом (не проверено запуском); новый пишет на место и отказывается класть дроби в строковую колонку | `TypeError: Invalid value '[0.0106383 ...]' for dtype 'str'` (smoke5.log, run_a.py:290) |
| `feval=mcc_eval` → `custom_metric=mcc_eval` (xgboost 2+; без своей цели метрика получает вероятности, как `feval`; ранняя остановка — по последней метрике последнего набора, `val-MCC`) | `TypeError: train() got an unexpected keyword argument 'feval'` (run_a.log, run_a.py:345) |
| `predict(..., ntree_limit=limit)` → `iteration_range=(0, limit)`, оба вызова | `TypeError: Booster.predict() got an unexpected keyword argument 'ntree_limit'` (run_a2.log, run_a.py:355) |
| `eval_mcc(train.Response, ...)` → `train.Response.values`: индекс `train` — нечётные позиции, `y_true[idx]` в новом pandas ищет метки и падает; старый pandas, по-видимому, возвращал NaN для отсутствующих меток (не проверено запуском). Результат (`best_proba`, `best_mcc`, `y_pred`) в посылку не идёт, вычисление оставлено | `KeyError: '[18890, 17406, ...] not in index'` (run_a3.log, run_a.py:116) |

Не правилось: `xgb.DMatrix(..., silent=True)` xgboost 3.4.1 принимает; `params['silent']` даёт только
предупреждение `Parameters: { "silent" } are not used.`

На пробном срезе (10 000 обучающих строк, 2 500 тестовых, smoke6.log) `LeaveOneOut` упал на тесте:
`ValueError: You are trying to merge on float64 and str columns for key 'L1_S24_F1582'` — в срезе у теста эта
колонка пуста (float), у обучения есть значения. На полной части (у теста 4 значения `T1`) ошибки нет, правка
не внесена.

## Шум

- `params['seed'] = i` (единственный фолд, seed 0) → `i + 1` в `patches-noise.json`.
