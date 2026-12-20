# Правки ноутбука slimlearn/lwk-acada-module6 для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1); правок совместимости
не понадобилось — ноутбук прошёл без них.

- Ввод: `build_inputs.py WORKDIR KAGGLE_DATA_DIR` собирает из `train_part.csv` и `test_part.csv` (tools/parts.py)
  файлы в раскладке соревнования: `train.csv.gz` с колонкой только обучающей таблицы `OutcomeSubtype`, возвращённой
  из train Kaggle по `AnimalID` (рамка её убирает, ноутбук читает её, печатает число пропусков в ячейке 8 и
  выбрасывает в ячейке 39; модели она не нужна); `test.csv.gz` с `AnimalID`, названным `ID`, как в test Kaggle;
  копию `sample_submission.csv.gz` (ячейка 66 только печатает её). Значения копируются текстом без изменений.
  Пути `/kaggle/input/shelter-animal-outcomes/` → `/work/` (ячейка 0).
- Вывод: в ячейке 64 сохраняются предсказанные метки (`labels = predictions`), в ячейке 69 к посылке автора
  (one-hot колонки классов) дописана колонка `OutcomeType` с метками, файл — `/work/seed_a/submission.csv`
  (`patches.json`) или `/work/seed_b/submission.csv` (`patches-noise.json`).
- Пропущены ячейки 19, 20, 23 (графики seaborn); снят импорт matplotlib и seaborn (ячейка 1). Ячейка 22 оставлена:
  колонку `AgeGroup` выбрасывает ячейка 39.
- Seed (решение 01.11 a): автор не задаёт seed ни разбиению `train_test_split` (ячейка 41), ни дереву `dtc_train`
  (ячейка 52). Запуск автора — `random_state=42` у обоих (`patches.json`), шумовой — `random_state=43` у обоих
  (`patches-noise.json`). Случайные леса, логистическая регрессия и `dtc_test` ячеек 50–52 оставлены без seed:
  они только печатают точность и в посылку не попадают.
