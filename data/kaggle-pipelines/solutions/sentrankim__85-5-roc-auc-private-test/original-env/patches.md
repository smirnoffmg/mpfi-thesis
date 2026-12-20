# Правки ноутбука sentrankim/85-5-roc-auc-private-test для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, LightGBM 4.7.0,
imbalanced-learn 0.14.2). `patches.json` — запуск с сидом автора (LightGBM без seed, библиотечные сиды по умолчанию:
feature_fraction_seed 2), `patches-noise.json` — тот же файл плюс `'seed': 1` в `params` (ячейка 79), шумовой запуск.

- Ввод и вывод: `/kaggle/input/GiveMeSomeCredit/cs-training.csv`, `cs-test.csv` → `/work/train_part.csv`,
  `/work/test_part.csv` (первая колонка `Unnamed: 0` — индекс, как у автора); последняя посылка (ячейка 88) →
  `/work/out/result.csv`; первая посылка в тот же `result.csv` (ячейка 75, SMOTE + лес) → `/work/result_smote_rf.csv`,
  вне папки посылок, чтобы сверялась последняя (21.10/1).
- `test.drop(columns=['SeriousDlqin2yrs'])` → с `errors='ignore'`: в нашей отложенной части цели нет (ввод).
  Лог smoke-прогона: `run.py, line 38 ... KeyError: "['SeriousDlqin2yrs'] not found in axis"`.
- Пропущены ячейки только с графиками: 12, 19, 25, 29, 30, 42, 61 (функция рисования матрицы ошибок и её импорты
  matplotlib/itertools), 62–64, 71, 72, 85; вместе с ними снят импорт matplotlib и seaborn в ячейке 1. Все обучения
  и кросс-валидации (ячейки 53, 56, 60, 69, 80) выполняются.
- Ограничение потоков (разрешённая правка): `RandomForestClassifier()` → `RandomForestClassifier(n_jobs=4)` в ячейках
  52 и 69. LightGBM у автора уже `nthread: 4`.
- Совместимость, по ошибкам прогонов:
  - `data.X.fillna(data.X.mean(), inplace=True)` (четыре строки ячейки 8) → присваивание колонке. pandas 3
    (Copy-on-Write) молча ничего не заполняет; лог: `run.py:48: ChainedAssignmentError: A value is being set on a copy
    of a DataFrame or Series through chained assignment using an inplace method` (так же строки 49–51). Пропуски
    иначе доходят до LightGBM, который их принимает без ошибки, и признаки расходятся с ноутбуком автора.
  - `drop(columns=['SeriousDlqin2yrs'], axis = 1)` → без `axis` (ячейка 46, две строки): лог
    `run.py, line 139 ... ValueError: Cannot specify both 'axis' and 'index'/'columns'`; вторая строка — тот же вызов.
  - `NearMiss().fit_sample` → `fit_resample` (ячейка 60): лог `AttributeError: 'NearMiss' object has no attribute
    'fit_sample'. Did you mean: 'fit_resample'?`
  - `lgb.train(..., early_stopping_rounds = 800, verbose_eval = False, ...)` → `callbacks = [lgb.early_stopping(800,
    verbose=False)]` (ячейка 80): лог `TypeError: train() got an unexpected keyword argument 'early_stopping_rounds'`.
- Не засеяны и оставлены как у автора: `data.sample(frac=1)` (ячейка 17), лес и SMOTE ячейки 69, классификаторы
  ячеек 52–56. Они кормят только под-выборку и первую посылку; на посылку LightGBM (ячейка 88) не влияют.
