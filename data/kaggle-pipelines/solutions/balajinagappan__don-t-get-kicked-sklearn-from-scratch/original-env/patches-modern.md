# Правки ноутбука balajinagappan/don-t-get-kicked-sklearn-from-scratch для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, numpy 2.5.3).

- Ввод и вывод: `/kaggle/input/DontGetKicked/training.csv`, `test.csv` → `train_part.csv`, `test_part.csv` (обучающая
  и отложенная части общего разбиения, рабочий каталог — каталог частей); `example_entry.csv` (заготовка посылки)
  заменён таблицей `RefId` отложенной части в том же порядке; посылка (вероятности леса, ячейка 62) в
  `out/Submissions.csv`.
- Пропущены ячейки разведки и графиков (6–16), печать словаря данных (19, файла нет в частях), печать пропусков и
  частот (22–25, 27–28, 30–32, 35, 40), константная модель (47), деревья решений и перебор глубины (49–52; посылку
  ячейки 52 перезаписывает ячейка 62), леса до итогового и перебор глубины (55–58), важность признаков (60–61).
  Оставлены 0, 3, 4, 21, 26, 34, 36, 38, 39, 41–45, 54, 59, 62.
- Совместимость, без изменения логики: `pd.set_option('future.infer_string', False)` — строки читаются как object, как
  в pandas автора (иначе `select_dtypes(include='object')` не видит текстовых колонок); сняты импорты matplotlib,
  seaborn, plotly (только графики); `replace(..., inplace=True)` и `fillna(..., inplace=True)` на колонке →
  присваивание (pandas 3, copy-on-write: иначе замены молча не действуют); `OneHotEncoder(sparse=...)` →
  `sparse_output`, `get_feature_names` → `get_feature_names_out` (scikit-learn 1.2+).
- Шумовой запуск: в ячейке 59 `RandomForestClassifier(..., random_state=42)` → `random_state=43`; разбиение 75/25
  ячейки 45 (`random_state=42`) не менялось — как и в адаптере, где seed модели получает только лес.
