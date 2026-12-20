# Правки скрипта eikedehling/stack-of-svm-elasticnet-xgboost-rf-0-55 для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, xgboost 3.4.1).

- Ввод: `../input/train.csv`, `test.csv` → обучающая и отложенная части; вывод — `/work/out/submission.csv`.
- Совместимость: в `AddColumns.transform` вызов `transform(X, y)` → `transform(X)` (у PCA и FastICA в новом
  scikit-learn нет `y` в `transform`; в старом он ни на что не влиял).
- Шум: автор не задаёт seed лесу, PCA, FastICA и XGBoost, два запуска одного скрипта уже различаются.
