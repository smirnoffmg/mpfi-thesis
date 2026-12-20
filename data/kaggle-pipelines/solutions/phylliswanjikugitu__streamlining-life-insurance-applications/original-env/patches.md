# Правки ноутбука phylliswanjikugitu/streamlining-life-insurance-applications для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, xgboost 3.4.1).
Два файла правок, каждый полный: `patches.json` — запуск с seed автора, `patches-noise.json` — шумовой запуск.

- Ввод: `../input/prudential-life-insurance-assessment/train.csv.zip`, `test.csv.zip` → `/work/train_part.csv`,
  `/work/test_part.csv` (обучающая и отложенная части общего разбиения, `index_col='Id'` как у автора).
  Вывод: `submissions.csv` → `/work/out/submissions.csv`.
- Пропущены ячейки, которые до посылки не доходят: печать пропусков (9, 10), графики и разведка (24, 26, 28, 30,
  33, 36, 41, 42, 82, 84–86), закомментированные MinMaxScaler и Optuna (45, 46, 68, 71, 74), сеть Keras и её тюнер
  (56–65), логистическая регрессия и лес (69, 75: сравниваются, не отправляются), проверка одной случайной строки
  (88, `random.randrange` без seed, на посылку не влияет) и pickle (94). Ячейка 85 заново обучает `xgb_model2` на
  тех же данных с теми же параметрами — пропуск не меняет модель посылки.
- Совместимость: сняты импорты matplotlib, seaborn, optuna, tensorflow, keras, keras_tuner, hyperopt (графики,
  сеть и закомментированные поиски; в окружении их нет). В ячейке 22 к `test_data['Product_Info_2'].replace(encoding_dict)`
  добавлено `.infer_objects()`: в pandas 3 замена строк числами оставляет колонку `object`, и xgboost её отвергает
  (`DataFrame.dtypes for data must be int, float, bool or category ... Product_Info_2: object`, проверено на малом
  прогоне); pandas 2.x времени ноутбука (2023) после такой замены сам приводил колонку к int64 — не проверено
  запуском, это поведение, объявленное устаревшим в pandas 2.2 с советом `infer_objects`. Обоим XGBClassifier
  (ячейки 72, 80) задан `n_jobs=4`, как в адаптере (CES_N_JOBS=4): по умолчанию xgboost берёт все ядра, а на
  машине параллельно работают другие прогоны.
- Seed: разбиение 75/25 автора (`random_state=1`, ячейка 49) зафиксировано и в шумовом запуске остаётся;
  `random_state` обоих XGBClassifier в запуске автора 1, в шумовом — 2.
