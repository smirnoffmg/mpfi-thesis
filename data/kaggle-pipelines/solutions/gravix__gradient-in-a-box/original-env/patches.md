# Правки ноутбука gravix/gradient-in-a-box для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, LightGBM 4.7.0).
Скрипт: `tools/to_script.py original/gradient-in-a-box.ipynb <dir>/original.py original-env/patches.json`,
запуск `python original.py <каталог посылки>`; шумовой запуск — с `patches-noise.json`.

- Ввод: `../input/train.csv`, `test.csv` → `train_part.csv`, `test_part.csv` (обучающая и отложенная части
  общего разбиения 20.10/2).
- Вывод: `submission.csv` → `<OUT>/submission.csv` (`OUT` — первый аргумент скрипта).
- Пропущены ячейки 1 (`os.listdir("../input")`), 3, 4 (число пропусков), 28, 29 (важность признаков и график);
  из ячейки 27 снята предварительная подгонка на 80 % (`lg.fit(x_train, ...)`): по ней автор выбрал 592 дерева,
  дальше её модель не используется — ячейка 30 строит новую. `params_lgb` ячейки 27 оставлены.
- Совместимость, без изменения логики: сняты импорты matplotlib и seaborn (только график ячейки 29) и xgboost
  (импортирован, нигде не используется); `get_feature_names()` → `get_feature_names_out()` (scikit-learn 1.2+);
  `pd.SparseDataFrame([pd.SparseSeries(...) ...])` → `pd.DataFrame(vectorized_features.toarray(), ...)` в обеих
  частях ячейки 21 (разреженных классов нет в pandas с 1.0; заполнитель SparseSeries — NaN, поэтому нули
  хранились как значения и плотная таблица несёт те же числа).
- Seed: автор seed не задаёт, но LightGBM без seed детерминирован — единственный случайный шаг, выбор колонок
  `feature_fraction`, берёт `feature_fraction_seed` по умолчанию 2. Запуск автора (`seed_a`) — как написано;
  шумовой (`seed_b`) — `num_trees = 592` → `num_trees = 592, feature_fraction_seed = 3` в ячейке 30.
  В адаптере seed модели — это `feature_fraction_seed`; авторский запуск соответствует seed 2.
