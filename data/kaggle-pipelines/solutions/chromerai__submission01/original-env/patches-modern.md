# Правки ноутбука chromerai/submission01 для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, numpy 2.5.3).

- Ввод и вывод: `/kaggle/input/DontGetKicked/training.csv`, `test.csv` → обучающая и отложенная части; посылка в
  `/work/out/`; рядом пишутся вероятности `proba.csv` (KNN.predict_proba) для сверки по AUC.
- Совместимость: `pd.set_option('future.infer_string', False)` — строки читаются как object, как в pandas автора;
  `fillna(..., inplace=True)` и `replace(..., inplace=True)` на колонке → присваивание (pandas 3, copy-on-write).
- Шум: случайности в решении нет (KNN, train_test_split с random_state 42), один прогон.
