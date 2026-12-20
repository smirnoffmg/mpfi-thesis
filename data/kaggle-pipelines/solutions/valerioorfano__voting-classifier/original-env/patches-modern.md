# Правки скрипта valerioorfano/voting-classifier для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, xgboost 3.4.1).

- Ввод: `../input/train.csv`, `test.csv` → обучающая и отложенная части общего разбиения (`tools/parts.py`).
- Вывод: `submission.csv` → `/work/out/submission.csv` (ID, TARGET). `/work/` — рабочий каталог сверки; на Mac
  его нет, при запуске `/work/` заменён каталогом сверки (`/private/tmp/valerio/work/`), а `/work/out/` —
  каталогом запуска `seed_a/` или `seed_b/`, где `tools/compare.py` ищет посылку.
- Совместимость: `sklearn.cross_validation.train_test_split` → `sklearn.model_selection.train_test_split`
  (модуль удалён в scikit-learn 0.20; разбиение `ShuffleSplit` то же).
- Потоки: `n_jobs=-1` у ExtraTrees и `nthread=-1` у xgboost → 2 (общий Mac); на результат не влияет.
- Seed (решение пользователя 01.11 (a)): у AdaBoost, ExtraTrees и GradientBoosting автора seed нет; в запуске
  автора им дан `random_state=1729` (seed xgboost и разбиения автора), в шумовом — 1730.
- Шумовой запуск (`patches-modern-noise.json`): `random_state` трёх моделей и `seed` xgboost → 1730;
  разбиение `train_test_split(..., random_state=1729)` не тронуто — оно у автора задано явно.
