# Правки ноутбука aaron95629/forest-cover-type-prediction для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, CatBoost 1.2.10),
из рабочей папки E71: пути относительные.

- Ввод: `/kaggle/input/forest-cover-type-prediction/train.csv`, `test.csv` → `train_part.csv`, `test_part.csv`
  (обучающая и отложенная части общего разбиения); `sampleSubmission.csv` → колонка `Id` из `test_part.csv`
  (образец посылки дал бы только Id тестовых строк в их порядке).
- Вывод: посылка в `out/Submission.csv`.
- Пропущены ячейки разведки и графиков: 2, 3 (`info`, `describe`), 6, 7, 9, 12, 13, 16, 17 (графики; 17 добавляет
  и тут же удаляет колонку `Train`), 10, 14, 22 (таблицы F- и χ²-статистик). На модель они не влияют.
- Совместимость, без изменения логики: сняты импорты matplotlib, seaborn (только графики), mlxtend, lightgbm и
  xgboost (импортируются, но не используются; в окружении адаптера их нет). `%matplotlib inline` снимает
  `tools/to_script.py`.
- Шумовой запуск: в `CatBoostClassifier` ячейки 29 добавлен `random_seed = 1` (у автора seed не задан,
  CatBoost по умолчанию берёт 0).
