# Правки скрипта anokas/simple-xgboost-starter-1335-lb для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, xgboost 3.4.1).
`patches.json` — прогон с seed автора, `patches-noise.json` — шумовой прогон; оба полные, пути через `/work/`.

- Ввод и вывод: `../input/train.csv`, `test.csv` → обучающая и отложенная части общего разбиения (20.10/2);
  посылка в `/work/out/testsub.csv` с `float_format='%.17g'` (запись float32 текстом без потери знаков).
- Совместимость: `from sklearn.cross_validation import train_test_split` → `sklearn.model_selection`. Ошибка первого
  smoke-прогона: `ModuleNotFoundError: No module named 'sklearn.cross_validation'` (строка 4 скрипта).
- Потоки: `params['nthread'] = 4` (у автора по умолчанию все ядра; ограничение допустимо по брифу, в адаптере —
  `CES_N_JOBS`). Вложенных пулов нет: user/real 1,15 на smoke-прогоне (10000 строк), 1,78 и 2,06 на полных.
- Остальное без правок. xgboost 3.4.1 предупреждает `Parameters: { "silent" } are not used` и
  `Pass evals as keyword args` — только предупреждения, модель не меняют; `silent` оставлен, как у автора.
  Графиков и печати в скрипте нет, ничего не пропущено.
- Шумовой прогон (`patches-noise.json`): дополнительно `params['seed'] = 1` (у автора seed бустера не задан,
  по умолчанию xgboost 0). Seed разбиения 4242 автора не меняется.
