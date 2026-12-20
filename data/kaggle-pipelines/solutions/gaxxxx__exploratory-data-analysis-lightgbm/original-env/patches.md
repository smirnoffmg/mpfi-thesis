# Правки ноутбука gaxxxx/exploratory-data-analysis-lightgbm для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, LightGBM 4.7.0).
Два файла правок, каждый полный: `patches.json` — запуск с seed автора (seed_a), `patches-noise.json` — шумовой
запуск (seed_b). Отличаются только seed и путём посылки.

- Ввод: `../input/train.csv`, `test.csv` → `/work/train_part.csv`, `/work/test_part.csv` (обучающая и отложенная
  части по домохозяйствам, 20.10/9).
- Вывод: `submission.csv` → `/work/seed_a/submission.csv` (в шумовом запуске `/work/seed_b/`). Порядок строк
  посылки совпадает с `test_part.csv` (проверено по `Id`), перестановка не нужна.
- Пропущена ячейка 26 (график важности признаков: только рисует, в посылку ничего не передаёт). Вместе с ней
  сняты импорты seaborn и matplotlib и строки `sns.set(...)`, `sns.set_palette(...)` из ячейки 1 (только оформление
  графиков). Печати ячеек 3, 7, 9, 18–20 и `train.corr()` ячейки 22 оставлены.
- Потоки: автор сам задал `n_jobs=4` у LGBMClassifier, других бустеров и пулов нет; правка не нужна. user/real
  полного прогона оригинала 14,26/27,84 с = 0,51 (адаптера 11,13/13,85 = 0,80): вложенных пулов нет.
- Seed (01.11 a): `StratifiedKFold(n_splits=kfold, shuffle=True)` без seed → `random_state=0` в запуске автора,
  `random_state=1` в шумовом. LightGBM у автора `random_state=None`, т. е. seed библиотеки по умолчанию
  (feature_fraction_seed 2 и др.; `colsample_bytree=0.93` его расходует, `subsample=0.96` без `subsample_freq` мешков
  не берёт). В запуске автора они оставлены (05.11 m), в шумовом `random_state=None` → `random_state=1`.
- Совместимость, по ошибкам прогонов:
  1. `early_stopping_rounds=400, verbose=100` → `callbacks=[lgb.early_stopping(400), lgb.log_evaluation(100)]`.
     Ошибка (smoke1.log): `TypeError: LGBMClassifier.fit() got an unexpected keyword argument 'early_stopping_rounds'`.
  2. В тот же вызов `fit` добавлен `eval_metric='multi_logloss'`. Ошибка (smoke2.log): `ValueError: For early stopping,
     at least one dataset and eval metric is required for evaluation` — при `metric='None'` LightGBM 4 не считает
     ни одной метрики. В LightGBM 2.1.2 (версия образа Kaggle 2018 года — не проверено) `LGBMClassifier.fit` имел
     `eval_metric="logloss"` по умолчанию, для многих классов превращал его в `multi_logloss` и записывал в
     `params['metric']` поверх `'None'` (sklearn.py 2.1.2, строки 416, 652, 666–667; прочитано в исходнике, не
     запускалось). Правка возвращает ту же метрику ранней остановки. Предсказание по лучшей итерации — и в 2.1.2
     (`Booster.predict`, num_iteration ≤ 0 → best_iteration), и в 4.7.
- Не правилось: `silent=True` — LightGBM 4 только предупреждает `Unknown parameter: silent`. `inplace=True` в оригинале
  стоит только на целых таблицах (`fillna`, `drop`), не на выбранной колонке: Copy-on-Write pandas 3 их не гасит.
  `replace({'no': 0, 'yes': 1}).astype(float)` на строковых колонках pandas 3 проходит без ошибки и предупреждения.
