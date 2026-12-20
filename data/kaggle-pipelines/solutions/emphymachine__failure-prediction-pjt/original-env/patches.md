# Правки ноутбука emphymachine/failure-prediction-pjt для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, LightGBM 4.7.0,
optuna 5.0.0). `patches.json` — прогон с seed автора (42), `patches-noise.json` — шумовой (43); различаются только
seed семплера и папкой вывода.

- Ввод: `build_inputs.py WORKDIR` собирает из общей обучающей части и отложенной (tools/parts.py) файлы автора:
  `train_numeric.csv`, `test_numeric.csv` (части без колонок дат, которые адаптер присоединяет к кадру),
  `train_date.csv`, `test_date.csv` (все колонки Kaggle `train_date` для тех же Id в том же порядке) и
  `sample_submission.csv` (Id отложенной части). Пути `../input/bosch-production-line-performance/*.csv.zip`
  → `/work/*.csv` в выполняемых чтениях (ячейки 5, 13, 23, 53, 55, 56, 62).
- Вывод: посылка в `/work/submission_seed_a.csv` (`_seed_b`), рядом вероятности положительного класса
  `predict_proba` финальной модели в `/work/seed_a/proba.csv` (`seed_b`) для сверки по ROC AUC: автор посылает
  метки `predict`.
- Пропущены ячейки только для показа: 27 (countplot), 49, 50 (графики optuna), 60 (печать MCC финальной модели на
  своих строках; в ноутбуке не хватает закрывающей скобки — SyntaxError), 61 (матрица ошибок, нужен matplotlib).
- Совместимость: снят импорт matplotlib и seaborn (их нет в окружении, графики пропущены); `display = print`
  (встроенная функция ноутбука, иначе NameError в ячейке 23); `pd.concat([train_date, chunk])` и то же для
  `test_date` пропускают пустую начальную таблицу — pandas 3.0 больше не игнорирует dtype пустых объектов в
  `concat` (whatsnew 3.0.0, GH 39122), колонки становились object, и LightGBM падал на `time_diff: object`;
  старый pandas брал dtype куска.
- Потоки: `n_jobs=4` у трёх LGBMClassifier (ячейки 38, 45, 59).
- Данные (02.11 (e)): `normal.sample(n=N, random_state=42)` → `n=min(N, len(normal))`. N = 300000 набран под
  1,18 млн строк Kaggle; в общей обучающей части около 79 500 нормальных строк, и pandas отказывает в выборке
  больше совокупности. Та же правка в адаптере.
- Seed (01.11 (a)): автор не задаёт seed семплеру Optuna; `optuna.create_study(..., sampler=TPESampler(seed=42))`,
  в шумовом прогоне 43. Фиксированные автором random_state 42 (выборка, train_test_split, StratifiedKFold) не
  тронуты; LGBMClassifier без seed — значения LightGBM по умолчанию (без бэггинга и доли признаков они ничего не
  разыгрывают).
