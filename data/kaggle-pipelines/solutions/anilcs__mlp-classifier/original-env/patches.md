# Правки скрипта anilcs/mlp-classifier для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, xgboost 3.4.1).

- Ввод: `../input/train.csv`, `test.csv` → обучающая и отложенная части общего разбиения (`/work/train_part.csv`,
  `/work/test_part.csv`).
- Вывод: `submission.csv` → `/work/out/submission.csv`, `float_format='%.17g'` (вероятности без округления).
- Потоки: после импортов добавлено `threadpool_limits(4)` (threadpoolctl) — BLAS на 4 потоках, как адаптер при
  `CES_N_JOBS=4` (общий Mac). Своих `n_jobs` у MLPClassifier нет. Не вызвано ошибкой; на результат не повлияло:
  оценки оригинала и адаптера совпадают до последнего бита.
- Совместимость, без изменения логики:
  - снят `import matplotlib.pyplot as plt` — `plt` в скрипте не используется, matplotlib в окружении нет;
    ошибка первого пробного запуска: `ModuleNotFoundError: No module named 'matplotlib'` (строка 1 скрипта);
  - `from sklearn.cross_validation import train_test_split` → `from sklearn.model_selection import train_test_split`
    (модуль удалён в scikit-learn 0.20; `train_test_split` в скрипте не вызывается); ошибка второго пробного запуска:
    `ModuleNotFoundError: No module named 'sklearn.cross_validation'` (строка 4 скрипта).
- Остальные импорты автора (xgboost, RandomForestClassifier, OneClassSVM, Pipeline) оставлены: они ставятся и не
  мешают; xgboost стоит в окружении только ради этого импорта.
- Шумовой запуск (`patches-noise.json`): то же плюс `random_state = 1235` → `1236` у MLPClassifier.
