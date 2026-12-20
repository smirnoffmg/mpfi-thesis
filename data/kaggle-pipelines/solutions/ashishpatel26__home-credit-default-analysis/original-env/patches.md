# Правки ноутбука ashishpatel26/home-credit-default-analysis для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, LightGBM 4.7.0).
`patches.json` — прогон автора (seed LightGBM по умолчанию), `patches-noise.json` — шумовой прогон; оба полные,
пути — через заглушку `/work/`.

## Ввод и вывод

- `/work/` — каталог `tools/parts.py` (`train_part.csv`, `test_part.csv`) и шесть побочных таблиц соревнования
  под их именами (`bureau.csv`, `bureau_balance.csv`, `previous_application.csv`, `POS_CASH_balance.csv`,
  `installments_payments.csv`, `credit_card_balance.csv`) — целиком, как их читает автор (в E71 это символические
  ссылки на файлы `dataset/kaggle_data/home-credit-default-risk/data/`).
- `../input/application_train.csv`, `application_test.csv` → `/work/train_part.csv`, `/work/test_part.csv` с
  `usecols`, отбрасывающим колонки с префиксами `BURO_ ACT_ CLS_ PREV_ APR_ REF_ POS_ INS_ CC_`: кадр адаптера
  (а за ним и части `parts.py`) уже несёт агрегаты побочных таблиц, а автор строит их сам из таблиц.
- Чтение `bureau.csv`/`bureau_balance.csv` правится в ячейке 7 (она переопределяет одинаковую ячейку 4, которая
  нигде не вызывается и осталась как есть).
- Посылка → `/work/out/submission.csv`, `float_format='%.17g'`.

## Пропущено (только графики)

- Ячейка 11 (`display_importances`, график важности) и её вызов в конце `kfold_lightgbm` — после записи посылки,
  в посылку ничего не идёт; вместе с ними сняты импорты matplotlib и seaborn. Обучение, печать AUC по фолдам и
  сбор важностей оставлены.

## Совместимость (20.10/7), по одной на ошибку; логи — прогоны на срезе 10000/2000 строк

1. `df.append(test_df)` → `pd.concat([df, test_df])`. smoke1.log: `AttributeError: 'DataFrame' object has no
   attribute 'append'` (строка 36 скрипта).
2. `one_hot_encoder`: к `dtype == 'object'` добавлен строковый тип pandas 3. smoke2.log, строка 27:
   `KeyError: 'CREDIT_ACTIVE_Active'` (текстовые колонки pandas 3 — `str`, не `object`, и не кодировались).
3. `df['DAYS_EMPLOYED'].replace(365243, np.nan, inplace= True)` → присваивание результата. smoke2.log, строка 3:
   `ChainedAssignmentError` (строка 43 скрипта): при Copy-on-Write pandas 3 замена по выбранной колонке молча
   ничего не делает (документация pandas, migration guide «Copy-on-Write»: «Updating a column selected from a
   DataFrame with an inplace method will also not work anymore»). Тихое изменение результата без правки.
4. То же для пяти колонок `prev[...]` (`DAYS_FIRST_DRAWING`, `DAYS_FIRST_DUE`, `DAYS_LAST_DUE_1ST_VERSION`,
   `DAYS_LAST_DUE`, `DAYS_TERMINATION`). smoke3.log, строки 11–39: `ChainedAssignmentError` (строки 118–122).
5. `fit(..., verbose= 100, early_stopping_rounds= 100)` → `callbacks=[lgb.early_stopping(100),
   lgb.log_evaluation(100)]` и `import lightgbm as lgb`. smoke3.log, строка 67: `TypeError: LGBMClassifier.fit()
   got an unexpected keyword argument 'verbose'`.
6. `pd.get_dummies(..., dtype=np.uint8)` — прежнее значение по умолчанию (pandas 0.19–1.x; с pandas 2.0 — `bool`).
   smoke4.log, строка 54: `ValueError: pandas dtypes must be int, float or bool` — `min`/`max` булевых колонок
   `CC_NAME_CONTRACT_STATUS_*` после левого соединения становятся `object` (True/False/NaN).
7. В LightGBM подаются матрицы `to_numpy(dtype=float)` (обучение, валидация, тест), как в принятом shivamb.
   smoke5.log, строка 52: `LightGBMError: Do not support special JSON characters in feature name` (например,
   `NAME_TYPE_SUITE_Spouse, partner`). Значения те же: LightGBM и сам переводит такой кадр в float64.

`nthread=4` стоит у автора, отдельный предел потоков не нужен; user/real полных прогонов 3,1 (seed автора) и
3,3 (шумовой).

## Seed

- Автор не задаёт seed LightGBM: прогон автора идёт с seed библиотеки по умолчанию (05.11 m; data_random_seed 1,
  feature_fraction_seed 2, bagging_seed 3, drop_seed 4, objective_seed 5, extra_seed 6).
- Шумовой прогон (`patches-noise.json`): в `LGBMClassifier` добавлены те же шесть seed + 1 (2, 3, 4, 5, 6, 7).
- Seed фолдов `random_state=1001` — авторский, не меняется ни в одном прогоне.
