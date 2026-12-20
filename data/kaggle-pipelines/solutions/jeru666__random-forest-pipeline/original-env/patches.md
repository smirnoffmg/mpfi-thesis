# Правки ноутбука jeru666/random-forest-pipeline для E71 (20.10/7)

Оригинал запускался в окружении адаптера (Python 3.12, numpy 2.5.3, pandas 3.0.6, scikit-learn 1.9.1, xgboost 3.4.1)
на общей обучающей части (80000 строк) и отложенной части (20000 строк) соревнования. Решение исключено (check.json):
базовый прогон падает на обучении леса; полных прогонов и сверки нет. Правки ниже — те, с которыми скрипт дошёл до
этой ошибки.

- Ввод и вывод: `../input/train.csv`, `test.csv` → `/work/train_part.csv`, `/work/test_part.csv`; `sample_submission.csv`
  (нигде не используется) → колонка `id` отложенной части; посылка в `/work/out/random_forest.csv`.
- Пропущены ячейки только с графиками и выводом: 13, 23, 24, 26, 27, 70; из ячейки 65 сняты две строки графика
  (`pp.plot.bar()`, `plt.show()`), расчёт `cols_to_delete` оставлен. С ними сняты импорты seaborn, missingno и
  matplotlib (лог: `ModuleNotFoundError: No module named 'seaborn'`, строка 3 скрипта).
- `from ggplot import *` снят: `ModuleNotFoundError: No module named 'ggplot'` (строка 8 скрипта); ggplot нигде не используется.
- `np.NaN` → `np.nan` в ячейках 44 и 53: `AttributeError: np.NaN was removed in the NumPy 2.0 release` (ячейка 44).
- `.astype(np.int)` → `.astype(int)` в ячейках 44 и 53: `AttributeError: module 'numpy' has no attribute 'int'` (ячейка 44).

После этого скрипт падает в ячейке 48 на `pipeline.fit(X_train, y_train)` (строка 255 скрипта):
`ValueError: Input X contains infinity or a value too large for dtype('float32')` — и на срезе 10000 строк, и на всей
обучающей части. Причина — признаки `_exp` ячейки 44: ячейка 34 переводит целые колонки в int8, `np.exp` от int8 даёт
float16, и у ps_ind_15, ps_car_06_cat, ps_car_11_cat, ps_calc_08, ps_calc_10, ps_calc_11, ps_calc_14 получается inf
(на срезе 10000 строк ps_car_11_cat_exp — inf в 9139 строках). Без int8 то же: exp(104) у ps_car_11_cat (максимум 104 и в
полном train Kaggle, и в нашей части) больше максимума float32. Что старый scikit-learn (0.19) так же отвергал inf в
`check_array` — по коду, не проверено запуском.
