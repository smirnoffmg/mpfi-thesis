# Правки ноутбука rinnqd/workshop-new-york-taxi-supcom для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, LightGBM 4.7.0).
Два файла правок: `patches.json` — запуск с seed автора (у LightGBM seed библиотеки по умолчанию, 05.11 m),
`patches-noise.json` — шумовой запуск; каждый полный, пути — заглушка `/work/`.

Ввод и вывод:
- `../input/train.csv` → `/work/train_part.csv` (обучающая часть общего разбиения 20.10/2); `nrows=2000000` оставлен
  (на нашей части в 80000 строк ничего не отсекает, 05.11 v); `../input/test.csv` → `/work/test_part.csv`.
- `sample_submission.csv` (ячейка 30) → ключи `key` из `/work/test_part.csv` в том же порядке и колонка `fare_amount`;
  ячейка 31 записывает в неё прогноз, как у автора.
- Посылка ячейки 32 → `/work/seed_a/lightgbm_model.csv` (шумовой запуск: `/work/seed_b/`); прогноз на валидации,
  её цель и pickle модели (ячейки 33–34, после посылки, выполняются) → `/work/side_a/` (`/work/side_b/`).

Ограничение потоков (разрешённая правка, общие ядра): `'nthread': -1` → `'nthread': 4` в `params` ячейки 28.

Совместимость (каждая — после ошибки прогона оригинала на срезе в 10000 строк обучающей части):
- снят `import matplotlib.pyplot as plt` (ячейка 0): `ModuleNotFoundError: No module named 'matplotlib'` (smoke1.log,
  строка 4); `plt` нигде не используется, графиков в ноутбуке нет;
- `sklearn.cross_validation` → `sklearn.model_selection` (ячейка 0): `ModuleNotFoundError: No module named
  'sklearn.cross_validation'` (smoke2.log, строка 4);
- `pd.to_datetime(train.key, format="%Y-%m-%d %H:%M:%S")` и то же для `test` (ячейки 4–5) → `format="ISO8601"`:
  `ValueError: unconverted data remains when parsing with format "%Y-%m-%d %H:%M:%S": ".0000001"` (smoke3.log,
  строка 17). Ключи `key` несут дробную часть секунды; pandas автора для ISO-подобного формата брал разбор ISO 8601
  и дробную часть принимал (не проверено запуском). Части даты в модель не входят;
- `verbose=10, early_stopping_rounds=500` в `model.fit` (ячейка 28) → `callbacks=[lgb.early_stopping(500),
  lgb.log_evaluation(10)]`: `TypeError: LGBMRegressor.fit() got an unexpected keyword argument 'verbose'`
  (smoke4.log, строка 43).

Ошибка автора (05.11 t, та же правка в адаптере): ячейки 29, 33 и 34 вызывают `lgb_model` — имя из закомментированного
блока `lgb.train` ячейки 28; обучена только `model` (`LGBMRegressor`), ей и предсказывается. Каждая правка — после своей
ошибки: `NameError: name 'lgb_model' is not defined` в ячейке 29 (smoke5.log, строка 3154), затем в ячейке 33
(smoke6.log, строка 3154) и в ячейке 34 (smoke7.log, строка 3154). Напечатанных автором результатов в ноутбуке нет
(выходы ячеек пусты), сверять правку не с чем.

Без ошибки, без правки: в ячейке 20 цепочечные присваивания `data["distCat_..."][mask] = ...` и `data.distCat[...] = ...`
под Copy-on-Write pandas 3 ничего не записывают (проверено на маленькой таблице: колонка остаётся NaN; предупреждение
`ChainedAssignmentError` скрыто фильтром предупреждений автора). Категории расстояний и средние кодировки цели этой ячейки
в список признаков модели (второй `features` ячейки 27) не входят, на посылку не влияют.

Ничего не пропущено: ячеек только с графиками нет.

Шумовой запуск: в `params` добавлен `'random_state': 1` (запуск автора — seed LightGBM по умолчанию, 05.11 m);
seed разбиения 123 (ячейка 25) не меняется.
