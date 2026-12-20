# Правки ноутбука hadeux/auto-simple-ensemble-model для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, xgboost 3.4.1,
LightGBM 4.7.0), из рабочей папки сверки.

- Ввод: `dir_ad` → `.`, `application_train.csv` / `application_test.csv` → `train_part.csv` / `test_part.csv`
  (обучающая и отложенная части общего разбиения, 20.10/2). Вывод: посылка в `out/submission.csv`.
- Пропущены ячейки 17, 18, 23, 27, 31, 35, 38, 43 (графики) и 26, 28–30, 33, 34, 36, 37, 41, 42 (одиночные модели
  с ранней остановкой, их важности, ROC и поиск порога: посылка берёт вероятность голосования, пороги в неё не
  входят). Из ячейки 39 оставлено удаление `SK_ID_CURR` из теста, сняты предсказания одиночных моделей и
  тепловая карта. Раз ячейки 26 и 33 пропущены, в ячейке 40 голосованию даны сами объявленные модели
  `XGBClassifier` и `LGBClassifier` вместо обученных `xgb` и `lgbm`: `VotingClassifier.fit` всё равно обучает их
  клоны, а в библиотеках автора ранняя остановка — аргумент `fit`, так что клоны те же.
- Совместимость, логика не меняется: сняты импорты seaborn, matplotlib (графики), statsmodels `ols` и
  category_encoders `TargetEncoder` (не используются); `pd.set_option('future.infer_string', False)`: строки
  как `object`, как их читал pandas автора (иначе `x.dtype != "O"` в ячейке 16 берёт медиану строк);
  в `outlier_replace` колонка приводится к float до записи границы (pandas 3 не пишет дробную границу в
  int-колонку, старый pandas повышал тип сам); `pd.get_dummies(..., dtype=np.uint8)` — тип по умолчанию у
  старого pandas (у pandas 3 bool, и `.values` вместе с float даёт матрицу object); `tree_method='gpu_hist'` →
  `'hist'` (GPU нет; в xgboost 3 `gpu_hist` нет).
- Шумовой запуск (`patches-noise.json`): `random_state = 42` → 43 у LightGBM, `seed = 23` → 24 у XGBoost.
