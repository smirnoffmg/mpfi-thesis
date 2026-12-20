# Правки скрипта yekenot/simple-stacker-lb-0-284 для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, numpy 2.5.3, scikit-learn 1.9.1,
LightGBM 4.7.0), `OMP_NUM_THREADS=2`, как адаптер с `CES_N_JOBS=2`.

- Ввод: `../input/train.csv`, `test.csv` → обучающая и отложенная части общего разбиения (`tools/parts.py`),
  абсолютные пути рабочего каталога сверки в `/private/tmp`.
- Вывод: `stacked_1.csv` пишется, как у автора, в каталог запуска (`seed_a/`, `seed_b/`).
- Совместимость, без изменения логики: сняты импорты `xgboost.XGBClassifier`, `catboost.CatBoostClassifier` и
  `rgf.sklearn.RGFClassifier` — модели, для которых они нужны, у автора закомментированы (строки 129–199), пакетов
  в окружении нет. Остальное работает как есть: `get_dummies` даёт bool-колонки, `np.array` таблицы — массив object,
  проверки входа LightGBM и scikit-learn приводят его к float64 (значения те же, что у uint8-колонок 2017 года);
  `LogisticRegression()` по умолчанию теперь lbfgs (дрейф версий, 20.10/7).
- Сиды: StratifiedKFold автора (`random_state=2016`) и `seed` 99 трёх LightGBM заданы автором и не меняются
  (`patches.json`).
- Шумовой запуск: `seed` 99 → 1 у трёх LightGBM (`patches-noise.json`); разбиение на фолды то же.
