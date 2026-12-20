# Правки скрипта hireme/start-with-the-boost для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, CatBoost 1.2.10).

- Ввод: `../input/train.csv`, `test.csv` → обучающая и отложенная части общего разбиения (`/work/train_part.csv`,
  `/work/test_part.csv`, пишет `tools/parts.py`); листинг `ls ../input` (строка 16) смотрит в `/work/`.
- Вывод: посылка `cat_predicts.csv` → `/work/seed_a/` (запуск с seed автора, `patches.json`) и `/work/seed_b/`
  (шумовой запуск, `patches-noise.json`).
- Совместимость: `gradient_iterations` → `leaf_estimation_iterations` — параметр переименован в CatBoost 0.5
  (RELEASE.md: «Training parameter `gradient_iterations` renamed to `leaf_estimation_iterations`»), смысл тот же.
- Шумовой запуск (`patches-noise.json`): `random_seed = i+200` → `i+300`.
- Остальное без изменений: число потоков CatBoost по умолчанию (все ядра), журнал обучения печатается.
