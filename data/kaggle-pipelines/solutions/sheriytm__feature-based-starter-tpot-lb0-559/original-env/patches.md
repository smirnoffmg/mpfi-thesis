# Правки ноутбука sheriytm/feature-based-starter-tpot-lb0-559 для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.5.2, TPOT 0.12.2,
xgboost 3.4.1). scikit-learn 1.5.2, а не 1.9.1 других адаптеров: TPOT 0.12.2 — последний выпуск с API
автора (`TPOTRegressor(generations, population_size, verbosity)`) — передаёт в `is_classifier` классы
оценщиков, а scikit-learn 1.6+ это запрещает (`TypeError: Expected an estimator instance`). TPOT 1.x — другой
алгоритм и другой API.

- Ввод: `../input/train.csv`, `test.csv` → `../train_part.csv`, `../test_part.csv` (обучающая и отложенная части
  общего разбиения, `tools/parts.py`); скрипт запускается из папки прогона, посылка `MB_TpotModels.csv` и
  `tpot_pipeline.py` пишутся туда же, без правки.
- Совместимость: сняты импорты matplotlib и seaborn и `color = sns.color_palette()` (только графики);
  `pd.set_option('future.infer_string', False)` — строки как `object`, как их читал pandas 2017 года (иначе
  проверка `dtype == 'object'` в ячейке 6 не находит текстовых колонок и разложения ячейки 7 падают на строках).
- Случайные шаги без seed (01.11/a): `train_test_split` ячейки 12 и `TPOTRegressor` ячейки 13 получили
  `random_state=0` (запуск автора). Порядок колонок `usable_columns = list(set(...))` (ячейка 9) зависит от
  хеш-seed процесса; заменён тем же набором имён в порядке таблицы — так же, как в адаптере.
- Шумовой запуск: оба `random_state=0` → `1` (замена в сгенерированном скрипте).
- Проверка обновлений TPOT (сеть, при `verbosity=2`) оставлена: на поиск она не влияет.
