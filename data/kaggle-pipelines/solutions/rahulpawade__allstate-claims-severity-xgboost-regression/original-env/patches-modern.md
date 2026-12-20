# Правки ноутбука rahulpawade/allstate-claims-severity-xgboost-regression для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, xgboost 3.4.1).

- Ввод и вывод: `../input/allstate-claims-severity/train.csv`, `test.csv` → обучающая и отложенная части; посылка в
  `/work/out/`; число строк обучения 188318 в `iloc` → `len(train)` (у общей обучающей части их 80000).
- Пропущена ячейка 8 (карта пропусков `sns.heatmap`), из ячейки 0 сняты импорты seaborn и matplotlib: на модель не
  влияют.
- Совместимость: `drop(columns=..., axis=1)` → `drop(columns=...)` (старый pandas молча пропускал `axis` при
  `columns`, нынешний отвергает сочетание); `select_dtypes(include=object)` в pandas 3 по-прежнему выбирает колонки str
  (с предупреждением об устаревании).
- Потоки: оригинал и адаптер запускаются в два потока (`OMP_NUM_THREADS=2` и `CES_N_JOBS=2`), код не меняется.
- Шум: `XGBRegressor()` → `XGBRegressor(random_state=1)` для второго прогона (у автора seed не задан, по умолчанию 0).
