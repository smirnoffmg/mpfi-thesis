# Правки ноутбука c0conuts/xgb-k-folds-fastai для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, xgboost 3.4.1).
`patches.json` — запуск с seed автора (27), `patches-noise.json` — шумовой запуск; файлы различаются только seed.

- Ввод: `PATH+'train.csv'`, `PATH+'test.csv'` → `/work/train_part.csv`, `/work/test_part.csv` (обучающая и отложенная
  части по домохозяйствам, 20.10/9). Вывод: `sample_submission.csv` → `/work/out/sample_submission.csv`.
- Пропущенных ячеек нет. Снят импорт `from IPython.display import HTML, display` (только показ; IPython в окружении
  нет, `HTML` и `display` нигде не вызываются).
- fastai 0.7 под Python 3.12 не ставится (зависит от torch < 0.4, bcolz, opencv). `from fastai.structured import *` и
  `from fastai.column_data import *` заменены на функции, которые ноутбук вызывает (`apply_cats`, `proc_df` и их
  помощники `fix_missing`, `numericalize`, `scale_vars`, `get_sample`), — дословно из `fastai/structured.py` пакета
  fastai 0.7.0 с PyPI (выложен 13.05.2018, ядро — июль 2018), без docstring; плюс импорты, которые давал
  `fastai.imports` (`np`, `pd`, `warnings`, `sklearn`). Из `column_data` ноутбук ничего не использует.
- `scale_vars` fastai строит `sklearn_pandas.DataFrameMapper`; sklearn-pandas 2.2.0 (последняя) не импортируется при
  scikit-learn 1.9 (`sklearn.utils.tosequence` удалён). Вместо него — заглушка с тем же поведением для этого вызова,
  сверенная с исходником `sklearn_pandas/dataframe_mapper.py` 2.2.0: каждый `[колонка]` обучается отдельно на
  `X[[колонка]].values` (`_get_col_subset` при `input_df=False`), выходы склеиваются `np.hstack`,
  `transformed_names_` — `'_'.join` списка колонок, задаётся в `transform`. Параметров по умолчанию (`default=False`,
  `df_out=False`, `sparse=False`) вызов не меняет.
- Совместимость pandas (ячейки 8–10); старое поведение проверено запуском pandas 0.23.4 (numpy 1.14.5, Python 3.6,
  docker `python:3.6-slim`) на игрушечной таблице с категориальными колонками:
  - `&` между категориальными колонками 0/1 (флаг `Extreme_conditions_flag`, ячейка 8): pandas 3 падает
    (`unsupported operand type(s) for &: 'Categorical' and 'Categorical'`), pandas 0.23.4 давал побитовое И значений
    (bool). Каждый операнд → `.astype(int)`; в ячейке 13 флаг всё равно приводится к float32, значения те же 0/1.
  - `groupper.mean()`, `groupper.std()` (ячейки 9, 10): pandas 3 падает на строковых колонках; pandas 0.23.4 молча
    отбрасывал строковые и категориальные колонки → `numeric_only=True`.
  - `groupper[['computer', 'television', 'qmobilephone', 'v18q1']].mean()`: pandas 0.23.4 отбрасывал категориальные
    `computer` и `television`, `technics` — сумма средних `qmobilephone` и `v18q1` → `mean(numeric_only=True)`, то же.
  - `groupper[['dis']].sum()` по категориальной `dis`: pandas 3 падает; pandas 0.23.4 суммировал значения (int64) →
    `.agg(lambda d: d.astype(int).sum())`.
- Потоки: в `xgb_params` добавлен `'nthread': 4` (машину делят три агента).
- Без ошибки, но заметно: pandas 3 предупреждает (Pandas4Warning), что `pd.Categorical` со значениями вне категорий
  в будущей версии упадёт; в 3.0.6 такие значения, как и у автора, становятся пропуском (код 0 после `proc_df`).
  Параметры `silent` и `n_estimators` xgboost 3 не использует (предупреждение); `n_estimators` не параметр
  `xgb.train` и тогда, `silent` в xgboost 0.7x только глушил журнал.
- Шумовой запуск: `'seed': 27` → `'seed': 28`. Разбиение на фолды автор зафиксировал сам (`random_state=1`), оно не
  меняется.
