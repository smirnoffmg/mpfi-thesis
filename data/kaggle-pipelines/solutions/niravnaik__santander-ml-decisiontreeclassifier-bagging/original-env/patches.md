# Правки ноутбука niravnaik/santander-ml-decisiontreeclassifier-bagging для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1). Файлы правок:
`patches.json` — запуск с seed автора (2022), `patches-noise.json` — шумовой запуск; каждый полный, пути через `/work/`.

- Ввод: `../input/santander-customer-satisfaction/train.csv`, `test.csv` → `/work/train_part.csv`, `/work/test_part.csv`
  (обучающая и отложенная части общего разбиения), `index_col=0` автора оставлен — ID уходит в индекс.
- Вывод: все три посылки автора сохранены. `sample_submission.csv` нет — `submit` строится как
  `pd.DataFrame(index=xtest.index)` (ID отложенной части, колонка TARGET автора). Посылки ячеек 4 и 5 пишутся в
  `/work/other/`, посылка ячейки 6 (переносится по 21.10/1) — в `/work/out/santander_result_dtr_4.csv`, чтобы в
  папке, которую читает `tools/compare.py`, был один csv.
- Пропусков нет: ячейки 0–6 выполняются целиком, включая одиночное дерево с `cross_val_score` (4) и подбор дерева (5).
- Потоки: `n_jobs=4` у `cross_val_score` и обоих `GridSearchCV` (общий Mac); у автора по умолчанию один поток, на
  результат не влияет (каждое дерево строится в одном процессе). После пробного прогона user/real = 268,3/72,6 = 3,7 —
  вложенных пулов нет, `threadpool_limits` не нужен.
- Совместимость (20.10/7), обе — после ошибки пробного прогона на 5000 строках:
  - `BaggingClassifier(base_estimator=dtc, ...)` → `estimator=dtc` (параметр переименован в scikit-learn 1.2 и удалён в
    1.4). Ошибка: `TypeError: BaggingClassifier.__init__() got an unexpected keyword argument 'base_estimator'`
    (`run.py`, строка 91, ячейка 6).
  - ключи сетки `base_estimator__max_depth`, `base_estimator__min_samples_leaf`, `base_estimator__min_samples_split` →
    `estimator__...`. Ошибка: `ValueError: Invalid parameter 'base_estimator' for estimator BaggingClassifier(...)`
    (`gcv4.fit`, ячейка 6).
- Шумовой запуск: `DecisionTreeClassifier(random_state=2022)` → 2023 и `BaggingClassifier(..., random_state=2022)` →
  2023; seed фолдов `StratifiedKFold(random_state=2022)` — фиксированное разбиение автора, не меняется (как
  valid_seed 18 у shivamb).
