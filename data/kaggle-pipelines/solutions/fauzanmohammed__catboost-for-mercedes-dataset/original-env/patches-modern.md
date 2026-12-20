# Правки ноутбука fauzanmohammed/catboost-for-mercedes-dataset для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, catboost 1.2.10).

- Ввод: `/kaggle/input/.../train.csv.zip`, `test.csv.zip` → обучающая и отложенная части (`../train_part.csv`,
  `../test_part.csv`, запуск из папки `seed_a`/`seed_b`); `sample_submission.csv.zip` → колонка `ID` отложенной части,
  в её порядке. Вывод — `kaggle_submission.csv` в папке запуска, как у автора.
- Совместимость: снят `from pyforest import *` (ячейка 5; `!pip install pyforest` to_script.py убирает сам): pyforest
  только лениво импортирует библиотеки, всё, что идёт в модель (`pd`, `np`, OrdinalEncoder, CatBoostRegressor),
  ноутбук импортирует явно.
- Шум: автор seed не задаёт, у CatBoost он по умолчанию 0, и два запуска совпадают; шумовой запуск
  (`patches-noise.json`) — те же правки и `CatBoostRegressor()` → `CatBoostRegressor(random_seed=1)`.
