# Правки ноутбука jxtz518/applied-machine-learning-is-feature-engineering для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, numpy 2.5.3, scikit-learn 1.9.1,
LightGBM 4.7.0). `patches.json` — запуск с seed автора, `patches-noise.json` — шумовой; файлы отличаются
только seed моделей и именем файла посылки.

- Ввод: `../input/train.csv`, `test.csv` → `/work/train_part.csv`, `/work/test_part.csv` (обучающая и
  отложенная части по домохозяйствам, 20.10/9). Вывод: посылка ячейки 143 → `/work/seed_a/vote.csv`
  (шумовой запуск — `/work/seed_b/vote.csv`).
- Пропущены ячейки, которые только печатают или рисуют и ничего не передают в посылку: 4, 7, 9, 13, 24–30,
  33, 35, 36, 38, 40, 43, 49, 50, 54, 56, 58, 63, 66, 72, 84, 106, 119 (график `grid_scores_` RFECV, атрибута
  в scikit-learn 1.2+ нет), 139. Из ячейки 91 снят только `sns.violinplot`; из ячейки 1 — импорт matplotlib и
  seaborn и настройки стиля.
- Совместимость (каждая правка — после ошибки в прогоне, кроме отмеченной):
  - `pd.set_option('future.infer_string', False)` — строки как `object`, как их читал pandas 2018 года
    (иначе `train_set.columns[np.where(...)]` в ячейке 122 падает на индексе строк pyarrow); как в принятом
    skooch/xgboost.
  - `train.append(test)` (ячейка 15) и `predictions.append(...)` (ячейки 127, 132) → `pd.concat` (pandas 2).
  - `int(Series)` в ячейке 45 → `int(Series.iloc[0])` (pandas 3 не приводит Series из одной строки к int).
    Ячейка правит `train` после того, как из него собран `data`, и в модель не попадает.
  - Ячейка 93: `agg([...])` по домохозяйству включает `Id` (строка) и `rez_esc-missing` (bool, у которого
    `range_` вычитает булевы). pandas 2+ падает (`std` по строкам), pandas 2018 года молча отбрасывал колонки,
    на которых падает функция (`except (TypeError, DataError)` / `except ValueError` в
    `_aggregate_multiple_funcs` pandas 0.23 — по коду, не проверено запуском). Правка повторяет это: агрегаты
    по колонке, колонка без агрегатов при TypeError/ValueError; отброшены `Id` и `rez_esc-missing`
    (печатается в журнал).
  - Ячейка 102: `groupby(...).transform("count")` записывается в одну колонку как первая колонка таблицы
    счётчиков (`.iloc[:, 0]`), как в принятом skooch/xgboost (тот же код).
  - Ячейка 102, отложенная часть (02.11 e): `test_set[test.age >= 18]` выравнивает булев ряд людей по меткам
    строк глав. В тесте Kaggle (23 856 человек) все метки глав были в ряду; в нашей отложенной части 1961
    человек, а метки её глав начинаются с 2375, и pandas падает (`Unalignable boolean Series`). Правка —
    метки за концом ряда не выбраны (`reindex(..., fill_value=False)`); та же правка в адаптере. Следствие:
    `num_over_18` у всех глав отложенной части равен 0.
  - Ячейка 113: `np.bool` → `bool` (numpy 1.24).
  - Ячейка 97: снят импорт `sklearn.preprocessing.Imputer` (удалён в scikit-learn 0.22; не используется).
  - Ячейки 127, 132: `early_stopping_rounds=` и `verbose=200` в `fit` → callbacks `lgb.early_stopping`,
    `lgb.log_evaluation(200)` (LightGBM 4); `from IPython.display import display` → `display = print`
    (IPython в окружении нет).
  - Ячейка 123, без ошибки (20.10/7, тихое изменение): LightGBM 4 передаёт пользовательской метрике мультикласса
    матрицу `[n_samples, n_classes]` (документация stable, `LGBMClassifier.fit`), LightGBM 3 — плоский вектор
    `[n_samples * n_classes]`, «group by class_id first, then group by row_id» (документация v3.3.5).
    `reshape(n_classes, -1)` автора на новой форме перемешивает строки; правка — транспонирование перед ним.
  - Ячейка 134: третье слияние даёт две пары одноимённых колонок `Target_x/Target_y`, pandas 2 это запрещает
    (`MergeError`); у этого слияния суффиксы `('_4', '_3')`. Голосование (`mode(axis=1)`) имён не видит.
- Потоки: `RandomForestClassifier(n_jobs=-1)` → `n_jobs=4`, `RFECV(n_jobs=-1)` → `n_jobs=1` (фолды по
  очереди, лес на 4 потоках; результат от числа потоков RFECV не зависит). LightGBM у автора уже `n_jobs=4`.
- Seed: автор фиксирует `random_state=10` у леса RFECV и у каждого LGBMClassifier; это seed модели (в
  адаптере — seed прогона). Шумовой запуск: 10 → 11 в обоих местах. Seed фолдов (103, 101) не меняется.
