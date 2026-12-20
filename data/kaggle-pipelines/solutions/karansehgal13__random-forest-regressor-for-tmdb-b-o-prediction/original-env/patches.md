# Правки ноутбука karansehgal13/random-forest-regressor-for-tmdb-b-o-prediction для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1).

- Ввод: `train_path`, `test_path` (ячейка 1) → `/work/train_part.csv`, `/work/test_part.csv` — обучающая и
  отложенная части общего разбиения (20.10/2).
- Вывод: посылка (ячейка 38) → `/work/out/submission.csv`.
- Пропущены ячейки 39–53: графики после посылки (столбцы средних, scatter_matrix, гистограммы, тепловые карты пропусков).
- Совместимость: правок не понадобилось. `fillna(..., inplace=True)` в ячейке 20 в pandas 3 ничего не меняет
  (предупреждение ChainedAssignmentError), но и у автора он ничего не менял: после LabelEncoder в ячейке 17
  пропусков в `runtime` нет (NaN получает свой код).
- Запуск с seed автора: `patches.json` (`random_state=1`). Шумовой запуск: `patches-noise.json` — те же правки
  и `RandomForestRegressor(random_state=1)` → `random_state=2`.
