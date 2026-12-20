# Правки ноутбука toshiakikunitomi/shelter-animal-outcomes-gw для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1).
Файлы: `patches.json` — запуск с seed автора, `patches-noise.json` — шумовой запуск; `make_inputs.py` строит
входные файлы автора из файлов `tools/parts.py`:
`make_inputs.py /work <kaggle_data>/shelter-animal-outcomes/data/train.csv.gz`.

- Ввод: `train.csv.gz` → `/work/train_part_subtype.csv`, `test.csv.gz` → `/work/test_part.csv`,
  `sample_submission.csv.gz` → `/work/sample_submission.csv` (по строке на отложенную строку, колонки посылки
  соревнования: ID и пять классов по алфавиту; ячейка 39 перезаписывает всё, кроме ID).
- Ввод: в ячейке 34 `test.drop('ID')` → `test.drop('AnimalID')`. Отложенная часть — строки обучающей таблицы,
  её ключ называется `AnimalID`, а не `ID`, как в тестовой таблице Kaggle. Правка ввода, поставлена до первого
  запуска.
- Ввод: `OutcomeSubtype` возвращена в обучающую часть (`make_inputs.py`, по `AnimalID` из train.csv.gz соревнования,
  после `OutcomeType`). Рамка снимает её как колонку только обучающей таблицы; ячейка 13 автора её только удаляет,
  до модели она не доходит. Ошибка первого пробного запуска (5000 строк), ячейка 13:
  `KeyError: "['OutcomeSubtype'] not found in axis"` (`train = train.drop('OutcomeSubtype', axis=1)`).
- Вывод: `submission.csv` → `/work/out/submission.csv`.
- Пропущены ячейки 5, 6, 8 (только графики) и 30 (график важности признаков). В ячейках 4, 7, 9, 10 сняты только
  строки графиков (`plt.figure(...)` и `sns.countplot(...)`); вычисления этих ячеек над копией `train_name`
  оставлены (ячейка 4 через `train_name = train` правит и `train` — так же, как потом ячейка 14). С графиками
  сняты импорты matplotlib и seaborn.
- Совместимость: правок не понадобилось. pandas 3 читает текст как `str`; `fillna(value=0)` у `Name` переводит
  колонку в object, нули на месте (проверено: 6124 пропуска → 6124 нуля); `select_dtypes(include=['object'])`
  по-прежнему выбирает колонки `str`, печатая Pandas4Warning (строки 140 и 214 скрипта). `inplace=True` в
  ноутбуке нет.
- Потоки: лес автора без `n_jobs` (один поток); user/real 2,08/2,26 с, ограничения не нужны.
- Шумовой запуск: `RandomForestClassifier(..., random_state=0)` → `random_state=1` (ячейка 29).
