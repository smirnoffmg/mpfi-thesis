# Правки ноутбука nishchalpandey/give-me-some-credit-project для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, xgboost 3.4.1).
Запуск с seed автора — `patches.json`, шумовой — `patches-noise.json` (полные файлы, отличаются одной строкой).

- Ввод и вывод: `/kaggle/input/GiveMeSomeCredit/cs-training.csv`, `cs-test.csv` → обучающая и отложенная части
  (`/work/train_part.csv`, `/work/test_part.csv`, с колонкой `Unnamed: 0`, как в файлах Kaggle); чтение
  `Data Dictionary.xls` и `sampleEntry.csv` снято (ячейка 2, дальше не используются; для xls нужен xlrd); посылка
  в `/work/out/submission.csv`.
- Пропущены: разведка и графики (0, 6, 9, 11–13, 16, 17); логистические регрессии и случайный лес с таблицами
  порогов (26–44) и сводная таблица моделей (49, она читает их оценки). На посылку (ячейка 51, XGBoost) они не
  влияют: общий `col_transformer` (ячейка 25 оставлена) заново обучается в ячейке 46 на тех же строках.
- Совместимость: сняты импорты matplotlib и seaborn и `plt.style.use` (ячейка 1, только графики);
  `precision_score(...).round(4)` и так же recall и F1 → `round(..., 4)` (ячейка 48: scikit-learn 1.9 возвращает
  метрику как float Python, у которого нет метода `round`). `use_label_encoder=False` оставлен: xgboost 3.4.1
  только предупреждает, что параметр не используется.
- Шум: `XGBClassifier(random_state=45)` → 46 (ячейка 45); seed разбиения 45 (ячейка 24) не меняется. Предсказания
  не меняются: subsample и colsample_bytree по умолчанию 1, случайных шагов у бустинга нет.
- `/work/` при запуске на Mac подставляется путём рабочей папки.
