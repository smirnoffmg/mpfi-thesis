# Правки скрипта ai2015/xgboost-benchmark-0-38019 для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, xgboost 3.4.1).
Два файла правок: `patches.json` (запуск с seed автора) и `patches-noise.json` (шумовой запуск); каждый полный.

- Ввод: `../input/train.csv`, `../input/test.csv` → `/work/train_part.csv`, `/work/test_part.csv`
  (обучающая и отложенная части общего разбиения 20.10/2, `tools/parts.py`; `Id` первой колонкой, как у Kaggle).
- Вывод: `xgboost_benchmark.csv` → `/work/out/xgboost_benchmark.csv`, `float_format='%.17g'`
  (значения целые, формат ничего не меняет).
- Ограничение потоков: `params["nthread"] = 4` (в обоих файлах). Вложенных пулов нет: один бустер за раз;
  `/usr/bin/time -p` полного прогона — user 2,13 с при real 2,11 с (seed_a), 2,19 / 2,19 (seed_b).
- Совместимость (20.10/7): `params["ndcg_exp_gain"] = False` в обоих файлах. Без неё первый пробный прогон
  (10000 строк) упал в `xgb.train`, строка 88 скрипта:
  `xgboost._c_api.XGBoostError: ... ranking_utils.h:372: Check failed: label_is_valid: Relevance degress must be
  lesser than or equal to 31 when the exponential NDCG gain function is used. Set ndcg_exp_gain to false to use
  custom DCG gain.` Метрика ранней остановки по умолчанию для `rank:pairwise` в xgboost 3 — ndcg@32, а Hazard
  доходит до 69; правка — та, что предлагает сообщение. Какую метрику брал xgboost автора (2015), не проверено.
  Та же правка в адаптере (ошибка та же в его пробном прогоне).
- Предупреждения без ошибки: xgboost 3 не использует `silent` и `scale_pos_weight` для этой цели; `evals`
  позиционным аргументом — FutureWarning. Ничего не правилось.
- Пропусков ячеек нет: печать «gini score on training set» (строки 88, 104) выполняется, как у автора.
- Шумовой запуск: `params["seed"] = 1` (автор seed не задаёт; у xgboost по умолчанию seed 0, он и есть seed
  авторского запуска).
