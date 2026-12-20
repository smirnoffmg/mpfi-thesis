# Правки ноутбука phamhuyen286/prudential-life-insurance-risk-prediction для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, scipy 1.18.1, xgboost 3.4.1)
с `OMP_NUM_THREADS=4` (xgboost берёт число потоков из OpenMP; адаптер — `nthread` из `CES_N_JOBS`).

- Ввод: `../input/prudential-life-insurance-assessment/train.csv.zip` → `/work/train_part.csv` (обучающая часть
  общего разбиения, `index_col='Id'` как у автора); в ячейку 24 дописано чтение `/work/test_part.csv` с колонками
  `features`.
- Вывод: автор не предсказывает тест — строки `X_test`, `dtest`, `test_preds` в ячейках 24 и 27 закомментированы, посылки
  нет. Дописано то, что эти строки готовят: в ячейке 27 `test_preds` и `dtest`, в цикле фолдов
  `test_preds += model.predict(dtest, iteration_range=(0, model.best_iteration)) / N_SPLITS`; в ячейке 28 — классы
  `final_rounder.predict(test_preds)` в `/work/out/submission.csv`. Модели, отбор признаков и пороги не меняются.
- Пропущены ячейки 13 и 21 (тепловые карты; ячейка 13 только считает корреляцию пропусков для графика) и 22 (копия
  `filtered_data.csv`, нигде не читается).
- Совместимость: правок не понадобилось.
- Шумовой запуск: `patches-noise.json` — то же и `SEED = 42` → `SEED = 1` (фолды StratifiedKFold и seed xgboost).
