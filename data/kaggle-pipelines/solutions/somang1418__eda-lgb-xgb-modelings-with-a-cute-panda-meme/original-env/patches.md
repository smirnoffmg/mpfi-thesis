# Правки ноутбука somang1418/eda-lgb-xgb-modelings-with-a-cute-panda-meme для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, LightGBM 4.7.0,
xgboost 3.4.1). `patches.json` — запуск с seed автора, `patches-noise.json` — шумовой запуск; файлы отличаются
только seed (см. ниже). Пути записаны через `/work/`.

## Ввод и вывод

- `../input/tmdb-box-office-prediction/train.csv`, `test.csv` → `/work/train_part.csv`, `/work/test_part.csv`
  (обучающая и отложенная части общего разбиения 20.10/2).
- `sample_submission.csv` нашего отложенного куска нет: `sam_sub = test[['id']].copy()` — те же id в порядке
  `test_part.csv` (до любых правок `test`).
- Посылка, которую переносит адаптер (последняя, 21.10/1), — `/work/out/blend_lgb_xgb.csv`; `lgb.csv`, `xgb.csv`
  и выгрузка ячейки 82 (`train_new.csv`, `test_new.csv`) — в `/work/out/extra/` (каталог создаётся там же),
  чтобы в каталоге запуска лежала одна посылка для compare.py.

## Пропущено (только графики и показ, в посылку ничего не передают)

- Ячейки 10, 12, 14–17, 22, 27, 28, 30, 32, 33, 37, 39, 43, 45, 46, 48, 52, 54, 63, 67, 72, 76–78: показ таблиц,
  графики, облака слов, печать асимметрии.
- В ячейках 41, 50, 56, 59, 62 снят хвост с графиком (`fig = plt.figure(...)` … `plt.show()`); списки
  `list_of_*`, из которых строятся признаки, оставлены. В `train_model` (ячейка 91) три строки графика важности
  (`plt.figure`, `sns.barplot`, `plt.title`) заменены на `pass`; возвращаемые значения те же.
- С ними сняты импорты, нужные только графикам: matplotlib (и `plt.style.use`), seaborn, plotly
  (и `py.init_notebook_mode`), `mpl_toolkits.mplot3d`, `nltk.corpus.stopwords`, `wordcloud`.
- Строка `eli5.show_weights(...)` ячейки 86 — показ весов; её импорт снят по ошибке ниже. Обучение одиночной
  LightGBM в ячейке 86 сохранено.

## Совместимость (каждая правка — после ошибки в прогоне оригинала, строка `run_a.py`)

1. `from pandas.io.json import json_normalize` → `from pandas import json_normalize`
   (строка 6: `ImportError: cannot import name 'json_normalize' from 'pandas.io.json'`; в pandas 2 функция
   убрана из `pandas.io.json`, импорт в ноутбуке не используется).
2. `import eli5` снят вместе с `eli5.show_weights` (строка 22: `ModuleNotFoundError: No module named 'eli5'`).
3. `verbose=…, early_stopping_rounds=200` в `LGBMRegressor.fit` (ячейки 86 и 91) →
   `callbacks=[lgb.early_stopping(200), lgb.log_evaluation(…)]` (строка 443:
   `TypeError: LGBMRegressor.fit() got an unexpected keyword argument 'verbose'`; LightGBM 4).
4. Бесконечности в матрицах xgboost заменены на ±float32 max (`np.nan_to_num(..., nan=np.nan, posinf=…, neginf=…)`):
   строки 545–546 (`xgb.DMatrix` обучающего и валидационного фолда), затем 550 и 551 (матрицы для `predict`),
   каждая — после `XGBoostError: ... Input data contains 'inf' or a value too large, while 'missing' is not set to 'inf'`
   (545, 550, 551; строку 546 с той же матрицей валидационного фолда правка 545 захватила вместе с ней).
   Бесконечности дают признаки автора: `release_year / log_budget` при бюджете 0 и т. п. (645 ячеек в обучающей
   матрице). xgboost времени автора их принимал; float32 max сохраняет их место выше любого конечного значения
   (поведение старого xgboost не проверено запуском). NaN остаются пропусками. LightGBM матрицы получает как есть.
   Та же правка в адаптере (`_finite`).
5. `ntree_limit=model.best_ntree_limit` → `iteration_range=(0, model.best_iteration + 1)` в двух `predict`
   (строка 550: `AttributeError: 'Booster' object has no attribute 'best_ntree_limit'`; xgboost 2 убрал атрибут).

Без ошибки, без правки: `train[k].fillna(..., inplace=True)` ячейки 24 под Copy-on-Write pandas 3 ничего не
делает, но даты выпуска не пропущены ни в одной части, поэтому матрицы признаков адаптера и оригинала совпадают
(проверено побитово по `train_new.csv`, `test_new.csv`, прочитанным с `float_precision="round_trip"`).
`'objective': 'reg:linear'` и `'silent'` xgboost 3.4.1 принимает.

## Потоки (внесено до первого запуска)

- `xgb_params` дополнены `'nthread': 4` (иначе xgboost берёт все ядра). LightGBM уже ограничен автором:
  `nthread = 4` в обоих `LGBMRegressor` имеет приоритет над `n_jobs = -1`.

## Seed (внесено до первого запуска)

- Ячейка 85: `train_test_split(X, y, test_size=0.2)` без seed (01.11 a) → `random_state=0` (запуск автора),
  `1` (шумовой). Этот разрез питает только одиночную LightGBM ячейки 86, в посылку не идёт; в адаптер не перенесён.
- LightGBM: seed по умолчанию библиотеки (feature_fraction_seed 2, data_random_seed 1 и др.) заменён seed запуска:
  в `params` добавлен `"seed": 11` рядом с авторским `"bagging_seed": 11` — как адаптер делает при seed 11.
- Шумовой запуск: `bagging_seed` и `seed` LightGBM 11 → 12, `'seed'` xgboost 11 → 12. Seed фолдов
  `KFold(random_state=42)` автор зафиксировал, он не меняется.
