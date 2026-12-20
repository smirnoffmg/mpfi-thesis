# Правки ноутбука muonneutrino/nyc-taxis-eda-and-mapping-position-to-borough для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, numpy 2.5.3).

- Ввод: `../input/nyc-taxi-trip-duration/train.csv`, `test.csv` → `/work/train_part.csv`, `/work/test_part.csv`
  (обучающая и отложенная части общего разбиения, 20.10/2). Датасет автора `muonneutrino/new-york-city-census-data`
  (`census_block_loc.csv`, `nyc_census_tracts.csv`) → `/work/census/`; его скачивает `fetch_census.py`
  (версия 2 на Kaggle, sha256 2e634034… и d63e160d…). Переписи нужны только для округов (ячейки 7–29) и дерева
  решений в CV (ячейки 30–32); в посылку они не попадают, но ноутбук читает их до неё.
- Вывод: `LinearModel.csv` → `/work/out/LinearModel.csv`.
- Пропущены ячейки 3, 5, 15, 17, 21, 22, 38 (графики) и 19–20 (плотности по тракту, нужны только графикам 21–22;
  в pandas 2+ `value_counts()` называет серию `count`, и ячейка 20 падает на `pu_area_norm.pu_tracts`).
- Совместимость, без изменения логики: снят импорт matplotlib (только графики; строка `%matplotlib inline`
  снимается `to_script.py`); `KFold(n_splits = nsplits,random_state=999)` → `KFold(n_splits = nsplits)` в ячейках
  32 и 43: scikit-learn 0.24+ отвергает `random_state` без `shuffle`, а старый его не использовал — фолды те же.
  CV только печатает оценки; посылка — модель, обученная заново на всех строках (ячейка 45).
- `np.max(x,0)` по скаляру и `X_out.columns.values[0] = ...` работают в текущих numpy и pandas без правки.
- Шумовой запуск (`patches-noise.json`): тот же файл правок. Случайного шага, доходящего до модели, в ноутбуке нет
  (единственный seed — `random_state=999` у KFold без перемешивания, только CV); второй запуск меряет
  невоспроизводимость самого счёта, она нулевая.
