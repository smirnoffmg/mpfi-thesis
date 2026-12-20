# Правки ноутбука jerifate/customer-satisfaction-modeling-logistic-lgbm для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, LightGBM 4.7.0,
imbalanced-learn 0.14.2). `patches.json` — запуск с сидом автора, `patches-noise.json` — шумовой запуск; оба полные.

- Ввод: `/kaggle/input/santander-customer-satisfaction/train.csv`, `test.csv` → `/work/train_part.csv`,
  `/work/test_part.csv` (обучающая и отложенная части общего разбиения). `sample_submission.csv` (ячейка 44) у нас нет:
  его заменяет таблица из колонки `ID` отложенной части с `TARGET = 0` — те же колонки, что у образца посылки.
- Вывод: `submission.csv` (ячейка 47) → `/work/out/submission.csv`.
- Пропущены ячейки только с графиками, ничего не передающие в посылку: 9, 12, 14, 15, 16, 19, 20, 30; в ячейке 34
  снята строка `y_over.value_counts().plot(...)` (только график; SMOTE в той же ячейке выполняется). С ними сняты
  импорты matplotlib и seaborn и `plt.style.use('seaborn')`. Таблицы и печать (ячейки 2–5, 8, 10, 11, 18, 22, 28, 29)
  оставлены.
- Совместимость, каждая — после ошибки прогона (журналы smoke-прогонов на срезе 10000 строк):
  - `import missingno as msno` снят: `ModuleNotFoundError: No module named 'missingno'` (smoke1.log, run.py строка 23);
    missingno нигде в ноутбуке не используется.
  - `import plotly.express as px` снят: `ModuleNotFoundError: No module named 'plotly'` (smoke2.log, строка 23);
    нигде не используется.
  - `import xgboost as xgb` снят: `ModuleNotFoundError: No module named 'xgboost'` (smoke3.log, строка 35);
    нигде не используется.
  - `early_stopping_rounds=300` → `callbacks=[lgb.early_stopping(300)]` (ячейка 42):
    `TypeError: train() got an unexpected keyword argument 'early_stopping_rounds'` (smoke4.log, строка 162;
    LightGBM 4 убрал аргумент).
  - `train_df['var3'].replace(-999999,2,inplace=True)` → `train_df['var3'] = train_df['var3'].replace(-999999,2)`
    (ячейка 22). Ошибки нет: под Copy-on-Write pandas 3 inplace-метод на выбранной колонке не меняет таблицу
    (руководство по миграции pandas, раздел Copy-on-Write: «Calling replace(..., inplace=True) on df["foo"] ... will
    not modify df under CoW»; предупреждение глушит `warnings.filterwarnings('ignore')` автора). Проверено на
    прогоне: после ячейки 22 в срезе 10000 строк осталось 21 значение -999999 (probe.log). У автора замена
    срабатывала; адаптер делает её.
- Потоки: `'n_jobs': -1` в параметрах LightGBM (ячейка 41) → 4 (общий Mac, 12 ядер на трёх агентов). После
  smoke-прогона user/real = 10.01/7.80 ≈ 1.3, вложенные пулы не текут, threadpoolctl не добавлялся.
- Сиды (01.11 a): у автора без сида разбиение 70/30 (ячейка 33), SMOTE (ячейка 34) и разбиение 50/50 (ячейка 40) —
  в запуске автора `random_state=0`, в шумовом `random_state=1`. LightGBM у автора на сидах библиотеки по
  умолчанию — в запуске автора они оставлены (05.11 m), в шумовом добавлен `'seed': 1`.
- Без сида оставлены (05.11 p), их вывод в посылку не попадает: PCA ячейки 27 (`svd_solver='auto'`, вывод только
  печатается и рисуется; автор заключает «We cant use PCA») и разбиение неотмасштабированной таблицы в ячейке 32
  (`x_train`, `x_test` дальше не используются). Оба вычисления в оригинале выполняются. Логистическая регрессия
  ячейки 38 (lbfgs, без случайности) тоже выполняется, её оценки только печатаются.
