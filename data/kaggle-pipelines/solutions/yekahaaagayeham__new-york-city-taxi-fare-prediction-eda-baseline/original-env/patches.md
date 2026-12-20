# Правки ноутбука yekahaaagayeham/new-york-city-taxi-fare-prediction-eda-baseline для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, xgboost 3.4.1,
matplotlib 3.11.2 — только для кривых подбора в ячейках 134–141).

- Ввод: `data_dir` → `/work/`; `train.csv` → `/work/train_part.csv`, `test.csv` → `/work/test_part.csv` (общее разбиение
  20.10/2); `sample_submission.csv` (ячейка 112) → `/work/sample_submission.csv`, который пишет
  `build_sample_submission.py <dir>`: ключи `test_part.csv` в его порядке, `fare_amount` = 11.35, как в файле Kaggle.
  Перед запуском: `python build_sample_submission.py <dir>`.
- Вывод: посылка, которая переносится (ячейка 146, `xgb_tuned_submission.csv`, последняя посылка, 21.10/1), —
  в `/work/out/`; остальные посылки (ridge, linear, rf, xgb) и выгрузка 20 % строк (ячейка 26) — в `/work/other/`.
- Пропущены ячейки только с графиками и показом, ничего не дающие посылке: 64 и 75 (`hist`), 68–70 (гистограмма и
  точечные графики по `df_fare`; `df_fare` нигде больше не читается), 72 (точечный график), 98 (`display`, в скрипте
  не определён). Вместе с ними снят импорт seaborn (ячейки 1 и 84): он нужен только этим ячейкам. matplotlib оставлен:
  `test_param_and_plot` (ячейки 136, 139, 141) обучает модели и рисует, эти ячейки сохранены целиком.
- Потоки (разрешённая правка совместимости): `n_jobs=-1` → `n_jobs=4` в `RandomForestRegressor` (ячейка 123),
  `XGBRegressor` (ячейки 129, 143) и `best_params` (ячейка 135). Внесено до первого запуска.
- Совместимость (20.10/7): `mean_squared_error(..., squared=False)` — в scikit-learn 1.6+ параметра нет; лог
  смоук-прогона: `TypeError: got an unexpected keyword argument 'squared'` (строка
  `train_rmse = mean_squared_error(train_targets, train_preds, squared=False)`, ячейка 106). Импорт заменён обёрткой,
  которая при `squared=False` берёт `np.sqrt` от MSE, как старая функция. Оценки только печатаются.
- 02.11 (e): в отложенной части одна строка без координат высадки (в тесте Kaggle таких нет). Лог смоук-прогона:
  `ValueError: Input X contains NaN. Ridge does not accept missing values encoded as NaN natively.` в
  `predict_and_submit(model1, 'ridge_submission.csv')` (ячейка 119). Вызовы `predict_and_submit` для Ridge и
  LinearRegression (ячейки 119, 120) обёрнуты в `try/except ValueError` с печатью ошибки: эти посылки не переносятся,
  модели обучаются и оцениваются как у автора. XGBoost переносимой посылки принимает NaN сам; в адаптере правки нет.
- Сиды: `random.seed(7)` (выборка 20 % строк, ячейка 25) и `train_test_split(..., random_state=42)` (ячейка 88) —
  зафиксированы автором и не меняются. Шумовой запуск (`patches-noise.json`): у итоговой модели (ячейка 143)
  `random_state=42` → `random_state=1`; больше ничего не отличается.
- `inplace=True` на выбранной колонке в ноутбуке нет; `df.drop_duplicates()` в ячейке 32 не присвоен и ничего не
  меняет — оставлен как есть.
