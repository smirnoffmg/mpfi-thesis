# Правки ноутбука rsizem2/forest-cover-type-feature-engineering для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1), каждый запуск из своей
папки (`seed_a/`, `seed_b/`) рядом с частями `tools/parts.py`.

- Ввод: `../input/forest-cover-type-prediction/train.csv`, `test.csv` → `../train_part.csv`, `../test_part.csv`
  (обучающая и отложенная части). `sampleSubmission.csv` (Id теста Kaggle) → `test[['Id']].copy()` — Id строк
  отложенной части в их порядке.
- Вывод: последняя посылка `features_submission.csv` (ячейка 36, 21.10/1) пишется в папку запуска.
- Пропущены ячейки 8–9: базовая посылка на исходных колонках (`baseline_submission.csv`). Она не меняет ни данных,
  ни модели последней посылки: `train_model` строит модели заново, список `features` ячейка 36 задаёт сама.
- Совместимость: `df.dtypes.iteritems()` → `items()` в двух местах `misc_features` (ячейка 11; `iteritems` удалён
  в pandas 2.0).
- Seed: автор задаёт `RANDOM_SEED = 0` и для фолдов, и для лесов (ячейка 1). Запуск автора — 0
  (`patches-modern.json`); шумовой запуск — `RANDOM_SEED = 1` (`patches-modern-seed1.json`).
