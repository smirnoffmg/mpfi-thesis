# Правки ноутбука gayathrydasika/xgb-regressor-basic для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, xgboost 3.4.1).
`patches.json` — прогон с seed автора (seed не задан, у xgboost по умолчанию 0), `patches-noise.json` — шумовой
прогон; файлы различаются одной строкой. Пути записаны через `/work/`.

- Ввод: `ls ../input` (ячейка 0) → `ls /work/`; `../input/train.csv`, `test.csv` (ячейка 3) → обучающая и
  отложенная части общего разбиения (`train_part.csv`, `test_part.csv`).
- Вывод: запись посылки у автора закомментирована (ячейка 8, `#final_df.to_csv("Output_1.csv")`); для сверки
  она включена: `/work/out/Output_1.csv` без индекса, `float_format="%.17g"`. Предсказания xgboost — float32, и
  pandas по умолчанию пишет их кратчайшей записью float32 (`74.476456`); прочитанная как float64, она отличается
  от того же числа адаптера до 4·10⁻⁶ (первая сверка: медиана относительной разницы 1,2·10⁻⁸, compare.py дал
  not_equivalent при пороге 0). С 17 знаками записывается точное значение, и разница стала 0.
- Ограничение потоков: `xgb.XGBRegressor()` → `XGBRegressor(n_jobs=4)` (разрешённая правка, машину делят три
  агента); user/real прогонов 0,96–1,0, вложенных пулов нет.
- Совместимость (каждая — после ошибки в прогоне оригинала):
  - снят `import matplotlib.pyplot as plt` (ячейка 2; `plt` нигде не используется):
    `ModuleNotFoundError: No module named 'matplotlib'` (smoke1.log, `run_a.py`, line 18);
  - `if clean_df[f].dtype == 'object':` (ячейка 4) дополнено `or pd.api.types.is_string_dtype(clean_df[f])`:
    pandas 3 читает строки в тип `str`, а не `object`, кодирование не срабатывало и xgboost падал
    `ValueError: could not convert string to float: 'k'` (smoke2.log, `model.fit(train_x,train_y)`, line 45);
  - `model.predict(data=x_test)` → `model.predict(x_test)` (ячейка 8): в xgboost 3.4 аргумент называется `X`,
    `TypeError: XGBModel.predict() got an unexpected keyword argument 'data'` (smoke3.log, line 67);
  - то же дополнение типа для `clean_test` (ячейка 7): `ValueError: could not convert string to float: 'az'`
    (smoke4.log, на `model.predict(x_test)`).
- `clean_test.fillna((-999), inplace=True)` — по всей таблице, не по выбранной колонке, в pandas 3 работает;
  пропусков в частях нет (0 в обучающей, 0 в отложенной).
- Пропущенных ячеек нет.
- Шумовой прогон (`patches-noise.json`): `XGBRegressor(n_jobs=4, random_state=1)` — seed библиотеки по
  умолчанию (0) заменён на 1 (05.11 m). При настройках по умолчанию (без подвыборки строк и колонок) seed ни на
  что не влияет: предсказания двух прогонов совпадают побитово.
