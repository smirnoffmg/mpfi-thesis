# Правки ноутбука btyuhas/bayesian-optimization-with-xgboost для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, xgboost 3.4.1,
bayesian-optimization 3.4.0). `patches.json` — прогон автора, `patches-noise.json` — шумовой прогон; оба полные.

- Ввод и вывод: `../input/train.csv` → `/work/train_part.csv` (колонки в том же порядке, что у Kaggle, поэтому
  `usecols=[1..7]` и `nrows` автора оставлены как есть), `../input/test.csv` → `/work/test_part.csv`; посылка в
  `/work/out/submission.csv` с `float_format='%.17g'`.
- Пропущена ячейка 24 (график важности признаков; в посылку ничего не передаёт) и импорт matplotlib в ячейке 1
  (нужен только ей).
- Потоки: `'nthread': 4` в параметрах `xgb.cv` (ячейка 17) и `params['nthread'] = 4` перед `xgb.train` (ячейка 22);
  других пулов нет (на полном прогоне user/real 11,22/6,85 с).
- Сиды (01.11 a): `train_test_split` ячейки 15 и `BayesianOptimization` ячейки 18 у автора без сида — в прогоне
  автора `random_state=0`, в шумовом `random_state=1`. Сиды xgboost (`seed` бустера и `seed` фолдов `xgb.cv`,
  по умолчанию 0) в прогоне автора оставлены по умолчанию (05.11 m); в шумовом — `'seed': 1` в параметрах
  `xgb.cv` и `xgb.train`, `seed=1` в `xgb.cv`.
- Совместимость (20.10/7), каждая — после ошибки прогона:
  - `xgb_bo.maximize(init_points=3, n_iter=5, acq='ei')` → `TypeError: BayesianOptimization.maximize() got an
    unexpected keyword argument 'acq'` (smoke-прогон, `run.py`, строка 112). bayes_opt 3 принимает функцию
    приобретения в конструкторе: `acquisition_function=acquisition.ExpectedImprovement(xi=0.0)`, импорт
    `acquisition`. `xi=0.0` — значение по умолчанию `maximize` в bayes_opt 0.x (не проверено запуском).
  - `params = xgb_bo.res['max']['max_params']` → `TypeError: list indices must be integers or slices, not str`
    (smoke-прогон, `run.py`, строка 116); в bayes_opt 3 лучшая точка — `xgb_bo.max['params']`, взята копией.
