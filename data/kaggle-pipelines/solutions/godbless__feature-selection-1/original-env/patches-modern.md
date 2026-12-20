# Правки скрипта godbless/feature-selection-1 для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, xgboost 3.4.1).

- Ввод: `../input/train.csv`, `test.csv` → обучающая и отложенная части общего разбиения (20.10/2).
- Вывод: посылка `submission.csv` (ID, TARGET) пишется в `/work/out/`.
- Совместимость, без изменения логики: `from sklearn.cross_validation import train_test_split` →
  `sklearn.model_selection` (модуля `cross_validation` больше нет; `train_test_split` в скрипте не вызывается);
  `seed=4242` → `random_state=4242` у XGBClassifier (xgboost 3).
- Потоки: `nthread=4` → `n_jobs=1`, как у адаптера (общий Mac); на деревья `hist` не влияет.
- Оставлено как у автора: тест нормируется по своим же колонкам (`normalize(test[features], axis=0)`), лес
  обучается на нормированных по строкам данных, а отбор режет ненормированные колонки.
- Шумовой запуск (`patches-noise.json`): `ExtraTreesClassifier(random_state=1729)` → 1739, `random_state=4242` у
  xgboost → 4252.
- Проверка вне compare.py: оригинал с лесом и xgboost на seed 4242 и адаптер на тех же seed дали вероятности,
  равные до 1e-16, и одинаковые метки.
