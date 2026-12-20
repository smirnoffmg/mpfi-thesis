# Правки ноутбука fakhretdinovarthur/notebookf0621d36da для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, catboost 1.2.10).

- Ввод: `/kaggle/input/springleaf-marketing-response/train.csv.zip` и `test.csv.zip` → обучающая часть и отложенная
  часть без цели (`parts.py`).
- Вывод: `test_pred_catboost.pickle` (ячейка 23) и `submission.csv` (ячейка 24) пишутся в `/work/out/`.
- Пропущены ячейки 26–39: две сети на torch и их посылки (`submission_nn.csv`, `submission_nn2.csv`); посылка
  CatBoost от них не зависит, переносится она по 21.10/1 (последняя посылка модели на библиотеке протокола).
- Потоки: `thread_count=4` в `CatBoostClassifier` (ячейка 21) — ограничение ядер, на ноутбуке трое агентов.
- Бэкенд: `task_type="GPU"` → `"CPU"` (ячейка 21). Без правки обучение падает:
  `CatBoostError: ... Environment for task type [GPU] not found` (сборка catboost для macOS без GPU; прогон 05.11 на
  срезе 2000 строк). Это не правка совместимости 20.10/7, а смена железа: на GPU у CatBoost другие умолчания —
  `border_count` 128 вместо 254, бутстрэп Bayesian вместо MVS с subsample 0.8 (документация catboost.ai,
  training parameters: border_count, bootstrap_type). Вынесено на REVIEW в `check.json`.
- Шумовой запуск (`patches-noise.json`): `random_seed=42 + fold` → `random_seed=43 + fold`; сид фолдов
  `StratifiedKFold(random_state=42)` не меняется.
- `pd.api.types.is_categorical_dtype` в pandas 3.0.6 есть (прогон на срезе прошёл), правка не нужна.
