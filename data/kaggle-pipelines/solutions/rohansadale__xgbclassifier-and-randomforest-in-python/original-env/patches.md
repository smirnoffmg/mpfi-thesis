# Правки ноутбука rohansadale/xgbclassifier-and-randomforest-in-python для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, xgboost 3.4.1).
`patches.json` — запуск с seed автора (XGBClassifier `seed=27`), `patches-noise.json` — тот же набор и `seed=28`.

- Ввод: `../input/train.csv` → `/work/train_part.csv` с пустой колонкой `OutcomeSubtype` (колонка только
  обучающей таблицы, 12.10/12, в рамке её нет; автор сразу её удаляет); `../input/test.csv` →
  `/work/test_part.csv`, колонка `AnimalID` переименована в `ID`, как в тестовой таблице Kaggle.
- Вывод: `xgbclassifier.csv` (посылка ячейки 9, переносится по 21.10/1) → `/work/out/`, `randomforest.csv`
  (ячейка 8) → `/work/rf/`; обе с `float_format='%.17g'`.
- Потоки: `RandomForestClassifier(n_jobs=4)` в ячейках 7 и 8 (поставлено до первого запуска; xgboost у автора уже
  `nthread=4`). user/real на полном запуске 59,8/19,2 с = 3,1.
- Совместимость, каждая после ошибки запуска (лог дымового запуска на 8000 строках):
  - `import matplotlib as plt` снят: `ModuleNotFoundError: No module named 'matplotlib'` (run.py, line 4);
    имя `plt` нигде не используется.
  - `sklearn.cross_validation` → `sklearn.model_selection`: `ModuleNotFoundError: No module named 'sklearn.cross_validation'`;
    `sklearn.grid_search` → `sklearn.model_selection`: `ModuleNotFoundError: No module named 'sklearn.grid_search'`;
    `from sklearn import cross_validation` → `from sklearn import model_selection as cross_validation`:
    `ImportError: cannot import name 'cross_validation' from 'sklearn'`.
  - `dataset.append(...)` → `pd.concat([...], ignore_index=True)`: `AttributeError: 'DataFrame' object has no
    attribute 'append'` (run.py, line 23).
  - Четыре `dataset[col].fillna(..., inplace=True)` (AgeuponOutcome, SexuponOutcome, Sterilized, Sex) →
    `dataset[col] = dataset[col].fillna(...)`: молчаливое изменение pandas 3 (Copy-on-Write), лог печатает
    `ChainedAssignmentError: A value is being set on a copy ... Such inplace method never works to update the
    original DataFrame` (run.py, lines 56, 60, 74, 76); без правки 79 из 5346 строк отложенной части остались бы
    без возраста, а Sterilized/Sex с пропуском — без единицы в дамми.
- 02.11 (e): `dataset.loc[0:26728,]` и `dataset.loc[26729:38185,]` (числа строк train и test Kaggle) →
  `loc[0:len(train) - 1,]` и `loc[len(train):,]`: на нашей части train_x захватывал отложенные строки,
  `ValueError: Found input variables with inconsistent numbers of samples: [13346, 8000]` (run.py, line 129).
  Та же граница в адаптере.
- Оставлено без правки: в сетке ячейки 7 значение `max_features='auto'` scikit-learn 1.9 отвергает, 10 из 30 подгонок
  получают nan (`FitFailedWarning`), лучший выбирается из `sqrt`/`log2`; результат только печатается, ячейка 8
  берёт `log2` вписанным числом. Что `auto` значило `sqrt` в версии автора — не проверено.
- 05.11 (p): случайные леса ячеек 7–8 без seed (как у автора): их выход (печать, `randomforest.csv`) в
  переносимую посылку не идёт; вычисление сохранено.
- Разбиение ячейки 6 (`random_state=0`) у автора зафиксировано и не меняется.
