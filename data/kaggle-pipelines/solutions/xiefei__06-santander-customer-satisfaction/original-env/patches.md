# Правки ноутбука xiefei/06-santander-customer-satisfaction для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, numpy 2.5.3, scikit-learn 1.9.1,
LightGBM 4.7.0, xgboost 3.4.1, tqdm 4.70.1). Два файла правок: `patches.json` — запуск с seed автора,
`patches-noise.json` — шумовой запуск; они отличаются одной строкой (ниже). Пути — заглушка `/work/`.
Логи запусков, на которые ссылаются правки, — пробные прогоны на срезе 3000 строк обучающей части и 750 строк
отложенной (случайная выборка, `random_state=1`), `s3k/run1.log` … `run8.log`.

## Ввод и вывод

- `../input/santander-customer-satisfaction/train.csv`, `test.csv` → `/work/train_part.csv`, `/work/test_part.csv`
  (обучающая и отложенная части общего разбиения, 20.10/2).
- Все промежуточные pickle автора (`/kaggle/working/*.pkl`, ячейки 146, 150, 165, 169, 190, 193) → `/work/out/`.
- Посылка (ячейка 238) → `/work/out/Normal_submission.csv` с `float_format='%.17g'`.
- Ячейка 225: выражение `model_lgb.best_score_, model_lgb.best_iteration_` обёрнуто в `print` (в скрипте выражение
  ничего не выводит); только вывод.

## Пропущено (только показ или запись файлов, в посылку ничего не идёт)

- Ячейки 15, 16 (`head`), 19 (`describe` в csv), 33–36 (определения функций графиков), 39, 48, 53, 55, 69, 72, 85,
  93, 95, 98, 109, 111, 114, 125, 127, 138, 140 (графики и печать по графикам), 195 (`plot_auc`), 201, 202, 207,
  208, 213, 214, 220, 221, 227, 228, 230, 231 (AUC моделей на валидации, ROC-кривые, таблица результатов),
  219, 226 (кривые обучения), 235, 236 (важность признаков в csv и график).
- Из ячеек 60, 74, 100, 116 убраны только вызовы `histplot_target` / `histplot_comb` (графики); присваивания
  оставлены.
- Сняты импорты matplotlib, seaborn и `sns.set(...)` (ячейка 12) — нужны только пропущенным графикам.
- Оставлены все обучения: подбор логистической регрессии и дерева (`RandomizedSearchCV`, cv=10), дерево и лес
  с калибровкой, XGBoost, LightGBM, а также логарифмированный, one-hot и response-encoded варианты данных
  (ячейки 167–190), хотя посылка их не использует.

## Потоки

`n_jobs=-1` в `find_best_params` (ячейка 196), `n_jobs=10` у леса (212), `n_jobs=-1, nthread=-1` у XGBoost (216)
и LightGBM (223) → 4 (общий Mac). Пользовательское время / реальное на полных прогонах 2,1 (484,6 с / 230,2 с) —
вложенных пулов нет.

## Совместимость (20.10/7), каждая — после ошибки или подтверждённого молчаливого изменения

- Ячейка 47: `train['var3'].replace(-999999, 2, inplace=True)` (и для `test`) → присваивание
  `train['var3'] = train['var3'].replace(-999999, 2)`. Ошибки нет: в pandas 3 (Copy-on-Write) inplace-метод на
  выбранной колонке — цепочечное присваивание и ничего не меняет (pandas, Migration guide, «Copy-on-Write»:
  «Calling replace(..., inplace=True) on df["foo"] ... will not modify df under CoW»; предупреждение скрыто
  `warnings.filterwarnings("ignore")` автора). Подтверждено на данных: после прогона без правки в
  `out/train.pkl` среза осталось 4 строки `var3 == -999999`, в `out/test.pkl` — 2.
- Ячейка 167 (`apply_log1p`, вариант "log", в посылку не идёт): `TypeError: Invalid value '[2.7080502 ...]' for
  dtype 'int64'` (run1.log) — pandas 3 не пишет дробные значения в целую колонку, старый pandas молча приводил
  колонку к float64. Перед присваиванием добавлено `df[col] = df[col].astype(float)` — то же приведение.
- Ячейка 172: `OneHotEncoder(sparse=True, ...)` → `sparse_output=True` (`TypeError: OneHotEncoder.__init__() got an
  unexpected keyword argument 'sparse'`, run2.log).
- Ячейка 172: `get_feature_names` → `get_feature_names_out` (`AttributeError: 'OneHotEncoder' object has no
  attribute 'get_feature_names'`, run3.log).
- Ячейки 206 и 212: `CalibratedClassifierCV(model, cv='prefit')` → `CalibratedClassifierCV(FrozenEstimator(model))`
  (`InvalidParameterError: The 'cv' parameter of CalibratedClassifierCV ... Got 'prefit' instead.`, run4.log);
  `FrozenEstimator` — замена `cv='prefit'` в документации scikit-learn.
- Ячейка 212: `max_features='auto'` → `'sqrt'` (`InvalidParameterError: The 'max_features' parameter of
  RandomForestClassifier ... Got 'auto' instead.`, run5.log); для классификатора `'auto'` означал `'sqrt'`.
- Ячейка 217: `eval_metric` и `early_stopping_rounds` перенесены из `fit` в `set_params` модели
  (`TypeError: XGBClassifier.fit() got an unexpected keyword argument 'eval_metric'`, run6.log; в xgboost 3.4.1
  у `fit` нет ни `eval_metric`, ни `early_stopping_rounds` — проверено по `inspect.signature`).
- Ячейка 224: `early_stopping_rounds=50, verbose=20` → `callbacks=[lgb.early_stopping(50), lgb.log_evaluation(20)]`
  (`TypeError: LGBMClassifier.fit() got an unexpected keyword argument 'early_stopping_rounds'`, run7.log; `verbose`
  у `fit` в LightGBM 4.7.0 тоже нет). LightGBM 4 при ранней остановке предсказывает лучшей итерацией; так же в
  адаптере.

`np.bool` в ячейке 163 ошибки не дал (в numpy 2 он снова есть) и не тронут.

## Случайность

- Разбиение 85/15 (ячейка 193) берёт глобальный генератор numpy, который автор засеял `np.random.seed(13154)`
  (ячейка 12); до разбиения генератор никто не трогает — разбиение фиксировано, как у автора, и в шумовом запуске
  тоже. В адаптере `random_state=13154`.
- `RandomizedSearchCV` (ячейки 199, 205) берут тот же глобальный генератор после разбиения; их результат в посылку
  не идёт (параметры моделей автор вписал руками), оставлены как есть (05.11 p).
- Лес и XGBoost — `random_state=42` автора в обоих запусках (в посылку не идут).
- Шумовой запуск (`patches-noise.json`): у `LGBMClassifier` (ячейка 223) `random_state=42` → 43. Это единственное
  отличие файлов.
