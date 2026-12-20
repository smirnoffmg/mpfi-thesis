# Правки ноутбука praxitelisk/tmdb-box-office-prediction-eda-ml для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, xgboost 3.4.1,
LightGBM 4.7.0, scikit-optimize 0.10.2, matplotlib 3.11.2, seaborn 0.13.2). `patches.json` — запуск автора,
`patches-noise.json` — шумовой запуск; оба полные, пути через заглушку `/work/`.

## Ввод и вывод

- `../input/train.csv`, `../input/test.csv` → `/work/train_part.csv`, `/work/test_part.csv` (общее разбиение, 20.10/2);
  `os.listdir("../input")` → `/work/`.
- Строка `sub_df = pd.read_csv('../input/sample_submission.csv')` (ячейка 6) снята: `sub_df` нигде не используется,
  а файла образца для отложенной части нет.
- Вывод: после ячейки 227 дописана запись посылки «Blend 19» (`blend_xgb_fs_tuned_lgb.csv`, последняя в ячейке 229,
  21.10/1) в `/work/seed_a/` (шумовой запуск — `/work/seed_b/`), id из `test_df`, `float_format='%.17g'`.
  Ячейка 229 (запись 28 файлов посылок) пропущена: она только пишет файлы.

## Пропущенные ячейки (только графики и показ, в посылку ничего не идёт)

8, 10, 12, 13, 16, 22, 26, 30 (облака слов), 40, 42, 62–70, 127, 129 (тепловые карты), 138, 141, 143, 145–150,
154–165, 171, 173, 175, 176, 183, 190, 197, 204, 210, 219, 229. Импорт `wordcloud` снят вместе с ячейками 22, 26, 30.
Графики внутри ячеек с вычислениями оставлены (поэтому в окружении есть matplotlib и seaborn). Все обучения,
включая ExtraTrees, RandomForest, их поиски, настроенный XGBoost ячейки 185 и поиск LightGBM ячейки 223, которые в
Blend 19 не идут, в оригинале сохранены.

## Ограничение потоков (до первого прогона)

xgboost `nthread=-1` → `nthread=4` в ячейках 180, 185, 212, 216; в оценщике поиска ячейки 182 `nthread = -1` →
`nthread = 2` (поиск сам запускает 2 обучения сразу, `n_jobs = 2`, итого 4 потока). LightGBM автор уже ограничил
(`nthread = 4`); ExtraTrees и RandomForest однопоточные. Проверка: полный прогон автора real 274,91 с, user 284,13 с
(user/real 1,03), вложенных пулов нет.

## Совместимость (каждая — после ошибки прогона оригинала на срезе 600 строк)

- `DataFrame.select(callable, axis=1)` удалён в pandas 1.0 → `train_df.loc[:, [col for col in train_df.columns if
  col.startswith(...)]]`, семь строк ячейки 172. Ошибка: `AttributeError: 'DataFrame' object has no attribute 'select'`
  (run1.log, строка 37).
- `import scikitplot as skplt` (ячейки 180, 187, 192, 194, 199) снят: модуль нигде не используется и в окружении
  не установлен. Ошибка: `ModuleNotFoundError: No module named 'scikitplot'` (run2.log, строка 33).
- `KFold(..., shuffle=False, random_state = 42)` → без `random_state` (восемь ячеек; без перемешивания seed ничего не
  менял). Ошибка: `ValueError: Setting a random_state has no effect since shuffle is False...` (run3.log, строка 38).
- xgboost 2+: `early_stopping_rounds=1000, eval_metric='rmse'` перенесены из `fit` в `set_params` модели (ячейки 180,
  185, 212, 216). Ошибка: `TypeError: XGBModel.fit() got an unexpected keyword argument 'early_stopping_rounds'`
  (run4.log, строка 40).
- Обратный вызов `status_print` снят из четырёх `bayes_cv_tuner.fit(..., callback = status_print)` (ячейки 182, 189,
  196, 203): scikit-learn 1.x заполняет `cv_results_` только после поиска, а функция автора читала его во время поиска и
  только печатала. Ошибка: `AttributeError: 'BayesSearchCV' object has no attribute 'cv_results_'` (run5.log, строка 285).
- LightGBM 4: `verbose=100, early_stopping_rounds=1000` в `fit` → `callbacks=[lgb.early_stopping(1000),
  lgb.log_evaluation(100)]` (ячейки 201, 206, 221, 225). Ошибка: `TypeError: LGBMRegressor.fit() got an unexpected
  keyword argument 'verbose'` (run6.log, строка 1199).

`objective='reg:linear'` (ячейка 182) xgboost 3.4.1 принимает без ошибки (предупреждения автор глушит
`warnings.filterwarnings("ignore")`) — не правился; адаптер передаёт то же значение.

## Seed

Запуск автора: все seed как у автора (42 у бустеров, оценщиков поиска и самих поисков; LightGBM — на своих seed по
умолчанию, 05.11 m). Шумовой запуск (`patches-noise.json`): 42 → 43 у XGBoost ячеек 180, 185, 212, 216, у оценщика и
поиска функции `bayesian_tuning` (ячейки 182, 214) и у поиска LightGBM (ячейка 203); LightGBM ячеек 201, 203, 206,
221, 225 получает `random_state=43`. Разбиение 70/30 (42), фолды поисков (42) и `bagging_seed` 11 не меняются;
ExtraTrees и RandomForest (в Blend 19 не входят) — тоже. Шумовой запуск не повторяет схему seed адаптера (у адаптера
seed LightGBM — свои по умолчанию + s), это просто другой набор seed.
