# Правки скрипта oysiyl/good-fun-with-ligthgbm для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, LightGBM 4.7.0;
xgboost 3.4.1 стоит только ради импорта в строках 30–31). `patches.json` — запуск с seed автора,
`patches-noise.json` — шумовой запуск; оба файла полные, отличаются одной правкой (последний пункт).

- Ввод: `make_inputs.py WORKDIR` берёт `train_part.csv` и `test_part.csv` из `tools/parts.py`, убирает колонки
  боковых агрегатов адаптера (`<таблица>|<колонка>`) и пишет `application_train.csv` / `application_test.csv`
  (обучающая и отложенная части общего разбиения, 80000 и 20000 строк); шесть боковых таблиц и
  `sample_submission.csv` — ссылки на полную загрузку Kaggle, как их читал автор. Пути `../input/` → `/work/`.
- Вывод: посылка в `/work/out/1submission.csv`, `float_format='%.17g'`.
- Ограничение потоков (до первого запуска, не по ошибке): `n_jobs=4` у `LGBMClassifier`,
  `threadpool_limits(1)` в начале скрипта (у автора нет вложенных пулов; LightGBM задаёт свои 4 потока сам).
  Проверка user/real: дымовой прогон 18,41 / 9,53 с, полные прогоны 189,92 / 85,94 и 207,14 / 92,13 с.
- Совместимость, каждая — после ошибки прогона:
  - `pd.set_option('future.infer_string', False)` — строки как `object`, как их читал pandas 2018 года.
    Ошибка дымового прогона: `avg_prev = prev.groupby('SK_ID_CURR').mean()` →
    `TypeError: dtype 'str' does not support operation 'mean'` (проверка `dtype == 'object'` в pandas 3 не находит
    строковых колонок, и они не кодируются one-hot).
  - `verbose=100, early_stopping_rounds=200` в `fit` → `callbacks=[early_stopping(200), log_evaluation(100)]`,
    импорт обоих из lightgbm. Ошибка: `TypeError: LGBMClassifier.fit() got an unexpected keyword argument 'verbose'`
    (строка `clf.fit(trn_x, trn_y,`).
  - `trn_x`, `val_x` и `test[feats]` подаются как `.to_numpy(dtype=float)` — те же колонки в том же порядке без
    имён. Ошибка: `lightgbm.basic.LightGBMError: Do not support special JSON characters in feature name.`
    (имена one-hot вроде `NAME_TYPE_SUITE_Spouse, partner`). `trn_x` остаётся тем же объектом в `eval_set`, так что
    LightGBM по-прежнему узнаёт в нём обучающую выборку.
- Ничего не пропущено: строки важности признаков (208–212) только считают таблицу и выполняются.
- Шумовой запуск (`patches-noise.json`): в `LGBMClassifier` добавлены `data_random_seed=2, feature_fraction_seed=3,
  bagging_seed=4, drop_seed=5, objective_seed=6, extra_seed=7` — значения LightGBM по умолчанию (1–6) плюс 1, то же,
  что seed 1 адаптера. Seed фолдов 546789 у автора задан и не меняется.
