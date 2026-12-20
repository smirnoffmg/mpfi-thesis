# Правки ноутбука ajay2409/xgb-boost-homesite-quote для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, xgboost 3.4.1).
`patches.json` — прогон с seed автора (у автора seed xgboost не задан, по умолчанию 0), `patches-noise.json` — тот же
набор правок плюс `random_state=1` в `XGBClassifier` (шумовой прогон).

- Ввод и вывод: `../input/homesite-quote-conversion/train.csv.zip`, `test.csv.zip` → обучающая и отложенная части
  (`/work/train_part.csv`, `/work/test_part.csv`); `sample_submission.csv.zip` → `QuoteNumber` отложенной части с
  колонкой `QuoteConversion_Flag` = 0.0 (у Kaggle-шаблона 173 836 строк, у отложенной части 20 000; автор только
  перезаписывает эту колонку предсказаниями); посылка в `/work/out/`.
- Пропущена ячейка 3 (`train.head()`, только показ). Ячейка 0 оставлена: в ней импорты numpy и pandas, обход
  `/kaggle/input` ничего не находит.
- Потоки: `nthread=-1` → `nthread=4` (ограничение потоков, общие 12 ядер; адаптер — CES_N_JOBS=4).
- Совместимость, каждая — после ошибки в пробном прогоне на срезе 5000/2000 строк:
  - снят `import matplotlib.pyplot as plt` (ни одна ячейка его не использует) —
    `ModuleNotFoundError: No module named 'matplotlib'` (smoke1.log, строка `import matplotlib.pyplot as plt`);
  - `clf.fit(train,y, eval_metric="auc")` → `clf.set_params(eval_metric="auc").fit(train,y)` (xgboost 3 принимает
    метрику только у модели; без eval_set она ничего не меняет) —
    `TypeError: XGBClassifier.fit() got an unexpected keyword argument 'eval_metric'` (smoke2.log);
  - `pd.set_option('future.infer_string', False)` — строки читаются как `object`, как в pandas автора: в pandas 3
    проверка `dtype=='object'` ячейки 12 пропускала 22 текстовые колонки без пропусков, и xgboost падал —
    `ValueError: DataFrame.dtypes for data must be int, float, bool or category ... Invalid columns:Field6: str, ...`
    (smoke3.log).
- Шум: `colsample_bytree=0.75)` → `colsample_bytree=0.75, random_state=1)` (только в `patches-noise.json`).
