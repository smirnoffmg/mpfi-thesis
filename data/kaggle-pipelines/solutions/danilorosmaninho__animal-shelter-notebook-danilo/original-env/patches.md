# Правки ноутбука danilorosmaninho/animal-shelter-notebook-danilo для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, xgboost 3.4.1,
scikit-optimize 0.10.2). `patches.json` — прогон с seed автора (лес `random_state=42`), `patches-noise.json` —
шумовой прогон: то же плюс `random_state=43` у леса посылки (ячейка 41). Номера ячеек — номера .ipynb.

- Ввод: `/kaggle/input/shelter-animal-outcomes/train.csv.gz`, `test.csv.gz` → `/work/train_part.csv`,
  `/work/test_part.csv` (обучающая и отложенная части общего разбиения, 20.10/2). В отложенной части ключ
  называется `AnimalID`, как в train; при чтении он переименован в `ID`, как в test.csv Kaggle (ячейка 32
  удаляет `ID`).
- Вспомогательный столбец: общая таблица соревнования не содержит `OutcomeSubtype` (столбец только обучающей
  таблицы, 12.10/12), а ячейка 32 удаляет его по имени. Ошибка без него (smoke-прогон 3, строка 23 лога):
  `KeyError: "['OutcomeSubtype'] not found in axis"`. `add_subtype.py WORKDIR` возвращает столбец в
  `train_part.csv` из train.csv.gz соревнования по `AnimalID` (на место после `OutcomeType`), остальные
  столбцы не меняются (проверено: без нового столбца таблица равна исходной). В модель столбец не попадает:
  ячейки, которые его печатают (14), пропущены как разведка, ячейка 32 его удаляет. Запускать перед прогонами.
- Вывод: посылка (ячейка 46) пишется в `/work/out/submission.csv` с `float_format='%.17g'`; ID — как у автора,
  номер строки + 1, порядок строк — порядок `test_part.csv`.
- Пропущены ячейки, которые только печатают таблицы или рисуют и ничего не передают в посылку: 2–6, 8, 10–16,
  18–20, 22–23, 25–31 (разведка; ячейки 25 и 28 меняют только `train_cat`/`train_dog`, которые дальше нужны лишь
  графикам), 42 (матрица ошибок), 43–45 (SHAP: объяснение и графики). Вместе с ними сняты импорты matplotlib,
  seaborn и shap. Обучения моделей (ячейки 34–41: k-NN, дерево, лес, XGBoost на разбиении автора 80/20 с печатью
  log loss, лес посылки) оставлены.
- Потоки: у двух `xgb.XGBClassifier` (ячейки 34 и 40) `n_jobs=4` (разрешённая правка; по умолчанию xgboost берёт
  все ядра). Остальные оценщики автора однопоточны по умолчанию (n_jobs=None). user/real: smoke 2,39/2,71 с,
  полный прогон 3,06/3,31 с — вложенных пулов нет.

Совместимость (20.10/7), каждая — после ошибки в прогоне:

- `infer_datetime_format=True` снят из обоих `read_csv` (ячейка 0). Smoke-прогон 1, строка 5 лога:
  `TypeError: read_csv() got an unexpected keyword argument 'infer_datetime_format'` (pandas 3 убрал аргумент;
  `parse_dates=[2]` оставлен, DateTime всё равно удаляется в ячейке 32).
- `pd.set_option('future.infer_string', False)` после импорта pandas — строки как `object`, как их читал pandas
  автора. Smoke-прогон 2, строка 37 лога: `TypeError: Invalid value '-1' for dtype 'str'` (ячейка 17 пишет число
  в строковый столбец).
- `df[col].fillna(..., inplace=True)` на выбранном столбце → присваивание `df[col] = df[col].fillna(...)` для
  `SexuponOutcome`, `IsIntact` (ячейка 17) и `HasName` (ячейка 21), в train и test. В pandas 3 (Copy-on-Write)
  такой вызов ничего не делает (документация pandas 3.0.6, Copy-on-Write, «Updating a column selected from a
  DataFrame with an inplace method will also not work anymore»). Smoke-прогон 2, строка 1 лога:
  `ChainedAssignmentError` на строке `train['SexuponOutcome'].fillna('Unknown', inplace=True)`. Для `IsIntact` и
  `HasName` правка проверена отдельным прогоном без неё (на полной обучающей части): четыре
  `ChainedAssignmentError`, у X `HasName` = 1 во всех 21383 строках (6124 животных без имени стали «с именем»),
  `IsIntact` = NaN в 14910 строках, и k-NN ячейки 36 падает: `ValueError: Input X contains NaN`.
- `gb.fit(X_train, y_train)` → `gb.fit(X_train, preprocessing.LabelEncoder().fit_transform(y_train))` (ячейка 40).
  Smoke-прогон 4, строка 54 лога: `ValueError: Invalid classes inferred from unique values of y. Expected:
  [0 1 2 3 4], got ['Adoption' ...]` (xgboost 1.6+ не кодирует строковые метки сам). Коды — в алфавитном порядке,
  как у прежнего встроенного кодировщика, столбцы `predict_proba` совпадают с `pd.get_dummies(y_test)`. Влияет только
  на печатный log loss XGBoost, не на посылку.

Печать автора и наша (log loss на его разбиении 80/20, seed 42): k-NN 1,932 / 2,055; дерево 1,097 / 1,035;
лес 0,863 / 0,862; XGBoost 0,888 / 0,897 (у нас — общая обучающая часть, 80 % от train Kaggle).
