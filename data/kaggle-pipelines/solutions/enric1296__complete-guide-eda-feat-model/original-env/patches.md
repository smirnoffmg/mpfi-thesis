# Правки ноутбука enric1296/complete-guide-eda-feat-model для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, xgboost 3.4.1,
catboost 1.2.10). Скрипт: `tools/to_script.py original/complete-guide-eda-feat-model.ipynb <dir>/original.py
original-env/patches.json`, запуск `python original.py <каталог посылки>` из пустого каталога (CatBoost пишет
`catboost_info/`, ячейки 139 и 141 — свои посылки в текущий каталог).

- Ввод: `path` → каталог частей; `train.csv`, `test.csv` → `train_part.csv`, `test_part.csv` (обучающая и
  отложенная части общего разбиения 20.10/2).
- Вывод: последняя посылка (ансамбль 0,3 · XGB FULL + 0,7 · CatBoost, ячейка 144, 21.10/1) пишется в
  `<OUT>/submission.csv`.
- Пропущены ячейки печати и графиков (7, 9, 11, 12, 14, 26, 27, 30, 31, 41, 44, 46, 47, 54, 61, 62, 67, 78, 83,
  98, 100, 102, 112, 114, 115, 128, 130–133, 137, 142, 145, 147) и модель xgb.train с ранней остановкой
  (119, 120, 122), которой нет в ансамбле; из ячейки 136 снято её предсказание и посылка, оставлено
  `X_test = test[features]` (его читает ячейка 139). Снят импорт seaborn.
- Совместимость, без изменения логики:
  `pd.set_option('future.infer_string', False)` — строки как `object`, как их читал pandas 2019 года (иначе в
  строковую колонку нельзя записать разобранные списки, ячейка 36);
  ячейка 22: `train.runtime[train.id == k] = v` → `train.loc[train.id == k, 'runtime'] = v` (21 строка) —
  цепное присваивание при copy-on-write pandas 3 молча ничего не меняет, старый pandas менял таблицу;
  без правки в обучающей части остаются нулевые runtime и бесконечные `budget_runtime_ratio`, на которых
  xgboost 3 падает;
  `dt.year` → `dt.year.astype('int64')` (ячейка 86) — pandas 3 даёт int32 и отказывается записать
  результат `apply` ячейки 95 (int64); до pandas 2 год был int64.
- Шумовой запуск (`patches-noise.json`): `seed = 12` → 13 у XGBRegressor, `random_seed=12` → 13 у CatBoost;
  разбиение ячейки 117 (`random_state=12`) не меняется, как и в адаптере. TruncatedSVD у автора без seed, так
  что и два запуска с одним seed различаются в компонентах SVD.
