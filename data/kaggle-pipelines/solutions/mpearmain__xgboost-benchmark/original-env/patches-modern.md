# Правки скрипта mpearmain/xgboost-benchmark для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, xgboost 3.4.1).

- Ввод: `../input/train.csv`, `test.csv` → обучающая и отложенная части общего разбиения (20.10/2), пути scratch-папки
  сверки. Вывод: вместо `sample_submission.csv` (строк в нём столько, сколько в тесте Kaggle) пишется `QuoteNumber`
  отложенной части (запоминается до строки 14, где автор его отбрасывает) и вероятность класса 1 `preds` в
  `<argv[1]>/xgb_benchmark.csv` (отсюда `import sys`).
- Совместимость, логика та же: `pd.set_option('future.infer_string', False)` — строки как `object`, как их читал
  pandas 2015 года (в pandas 3 текстовые колонки получают тип `str`, и проверка `dtype=='object'` в строке 39 их
  не нашла бы); `sklearn.cross_validation` → `sklearn.model_selection` (модуль удалён,
  `train_test_split` в скрипте не вызывается); `clf.fit(train, y, eval_metric="auc")` → `clf.fit(train, y)`:
  xgboost 3 не принимает `eval_metric` в `fit`, а без `eval_set` метрика ничего не считала и на модель не влияла.
  `silent=True` оставлен: xgboost 3 только предупреждает, что параметр не используется.
- Ресурсы: `nthread=-1` → `4` (на Mac параллельно идут другие сверки); деревья от числа потоков не зависят.
- Seed: автор его не задаёт, у XGBClassifier по умолчанию 0 (и в xgboost 3.4.1 `random_state=None` даёт те же
  деревья, что 0). Запуск seed_a — скрипт как есть (patches-modern.json), шумовой seed_b — то же плюс
  `colsample_bytree=0.8, random_state=1)` в конструкторе модели.
