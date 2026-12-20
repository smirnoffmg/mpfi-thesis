# Правки скрипта ezietsman/simple-python-lightgbm-example для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, LightGBM 4.7.0).

- Ввод: `../input/train.csv`, `test.csv` → `/work/train_part.csv` и `/work/test_part.csv` — обучающая и отложенная
  части общего разбиения (20.10/2).
- Вывод: `submission.csv` → `/work/out/submission.csv`.
- Совместимость, без изменения логики: `early_stopping_rounds=100` в `lightgbm.train` → `callbacks=[lightgbm.early_stopping(100)]`
  (LightGBM 4 убрал аргумент).
- Шумовой запуск (`patches-noise.json`): то же плюс `'seed': 1` в `parameters`. Автор seed LightGBM не задаёт, запуск
  автора идёт на значениях LightGBM по умолчанию; разбиение на валидацию остаётся `random_state=42`.
- Оба запуска — с `OMP_NUM_THREADS=4` (общая машина).
