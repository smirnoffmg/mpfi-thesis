# Правки ноутбука rocklen/santander-customer-satisfaction для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, imbalanced-learn 0.14.2,
catboost 1.2.10). `patches.json` — прогон с seed автора, `patches-noise.json` — шумовой прогон; оба полные,
пути — заглушка `/work/`.

- Ввод: `../input/santander-customer-satisfaction/train.csv`, `test.csv` → обучающая и отложенная части общего
  разбиения. Чтение `sample_submission.csv` снято: `sample` только показывается (ячейки 9, 10, 43).
- Вывод: посылка `Submission1.csv` → `/work/out/`; рядом пишутся вероятности `proba.csv`
  (`cla.predict_proba(x_test)[:, 1]`) для сверки по AUC — автор посылает метки `predict`.
- Пропущены (только показ, на посылку не влияют): `!ls` (4), head/shape/isnull/describe/info (7–14, 18), поиск
  дублей (15), boxplot (19), подсчёт и графики классов (24, 30), сравнение шести моделей на трёх масштабах
  (35–36: XGBoost `gpu_hist` и CatBoost на GPU, их обученные модели посылку не строят), показ `sample` (43).
  Сняты импорты seaborn, matplotlib (только графики), XGBClassifier и LGBMClassifier (только в ячейке 35).
- Бэкенд: `CatBoostClassifier(task_type = 'GPU')` → CPU (`task_type` снят). Это не правка совместимости 20.10/7, а
  смена бэкенда — вопрос пользователю в `check.json` (e70.review). По документации CatBoost у CPU и GPU разные
  умолчания: `border_count` 254 против 128, `bootstrap_type` MVS (subsample 0,8) против Bayesian. Адаптер
  тоже на CPU, так что сверка их не различает.
- Потоки: `thread_count = 4` у CatBoost (общий Mac); по документации CatBoost на CPU число потоков на результат не
  влияет.
- Seed (01.11 a): `RandomUnderSampler()` автора без seed → `random_state = 0` в прогоне автора; seed CatBoost не
  задан, по умолчанию 0. Шумовой прогон: `RandomUnderSampler(random_state = 1)` и `random_seed = 1` у CatBoost.
  `train_test_split(..., random_state = 42)` автора (ячейка 39) не тронут ни в одном прогоне.
- Запуск из отдельного рабочего каталога: CatBoost пишет туда `catboost_info/`.
