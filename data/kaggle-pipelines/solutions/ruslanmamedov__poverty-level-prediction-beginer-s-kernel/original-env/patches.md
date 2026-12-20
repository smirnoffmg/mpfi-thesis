# Правки ноутбука ruslanmamedov/poverty-level-prediction-beginer-s-kernel для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 2.2.3, featuretools 1.31.0, woodwork 0.31.0,
scikit-learn 1.9.1, LightGBM 4.7.0). pandas 2, а не 3: featuretools 1.31 и woodwork 0.31 вышли до pandas 3, а
цепочечные записи на месте ячеек 33–34 (`v2a1_na_corr.v2a1.where(..., inplace=True)` через псевдоним `train_df`,
`train_df['v2a1'].fillna(..., inplace=True)`) в pandas 2 доходят до таблицы, как у автора; проверено на игрушечной
таблице.

- Ввод: `../input/train.csv`, `test.csv` → обучающая и отложенная части по домохозяйствам (20.10/9).
- Вывод: посылка `LGBClassification.csv` → `/work/out/`.
- Пропущены ячейки разведки, графиков и печати (2, 6–10, 12–14, 17, 19–21, 23–24, 26–27, 29–30, 32, 35, 37, 39–43,
  45, 47, 49–50, 55–56, 58–66, 75, 83–84, 87, 89, 92–93), установка featuretools (77), закомментированный H2O AutoML
  (100–101), матрица ошибок (104), важность признаков (109), гистограмма и показ посылки (113–114). Ячейка 60
  добавляет и сразу удаляет колонку `Target1` — пропущена без последствий.
- Совместимость, без изменения логики: сняты импорты matplotlib и seaborn и настройки стиля графиков;
  `pd.DataFrame.corr` подменён на `numeric_only=True` (старый pandas сам брал только числовые колонки; корреляции
  ячеек 33, 51–54, 57 только печатаются, в ячейке 91 таблица уже числовая); `fillna(df.mean())` ячейки 36 →
  `mean(numeric_only=True)`; `train_df.append(test_df, sort=True)` → `pd.concat(..., sort=True)`; featuretools 1.x:
  `entity_from_dataframe(entity_id=...)` → `add_dataframe(dataframe_name=...)`, `normalize_entity(base_entity_id,
  new_entity_id, additional_variables)` → `normalize_dataframe(base_dataframe_name, new_dataframe_name,
  additional_columns)`, `target_entity` → `target_dataframe_name`, `n_jobs=-1` → `1` (в 1.x параллельность идёт через
  кластер dask; признаки от этого не меняются); `select_dtypes(exclude=['object'])` ячейки 88 дополнено `'string'`
  (featuretools 1.x отдаёт ключ домохозяйства `idhogar` строковой колонкой pandas, у автора это был `object`);
  `np.bool` → `bool`; `silent=True` → `verbose=-1` (параметр снят в LightGBM 4); `verbose=True,
  early_stopping_rounds=400` в `fit` → callbacks `lgb.early_stopping(400)`, `lgb.log_evaluation(100)` (LightGBM 4);
  `print(plt.hist(y_pred))` → печать счётчиков классов.
- Сид (решение 01.11 a): у автора `LGBMClassifier(random_state=None)`; запуск автора — `random_state=0`, шумовой
  запуск — `random_state=1`. Разбиение `train_test_split(..., random_state=123)` у автора засеяно и не меняется.
