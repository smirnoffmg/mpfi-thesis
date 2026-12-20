# Правки ноутбука tunguz/eda-model для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, LightGBM 4.7.0,
xgboost 3.4.1). Два файла правок, каждый полный: `patches.json` — запуск с seed автора, `patches-noise.json` —
шумовой запуск; `/work/` — заглушка рабочего каталога (обучающая часть `train_part.csv` и отложенная
`test_part.csv` от `tools/parts.py`).

- Ввод: `../input/train.csv`, `test.csv` → `/work/train_part.csv`, `/work/test_part.csv` (общее разбиение по
  домохозяйствам, 20.10/9). `sample_submission.csv` для нашей отложенной части нет: вместо него читается колонка
  `Id` из `/work/test_part.csv` — те же строки в том же порядке, `Target` автор записывает сам (ячейка 37).
- Вывод: посылка в `/work/out/simple_lgbm_xgb_1.csv`.
- Пропущены ячейки только показа: 3 (`os.listdir("../input")`), 17 (гистограмма цели), 20 (`pd.value_counts`
  цели); вместе с ними сняты импорты matplotlib и seaborn. Остальные ячейки показа (shape, info, describe)
  оставлены, они проходят.
- Потоки (разрешённая правка совместимости): у LightGBM `'num_threads': 6` → 4, у xgboost добавлен
  `'nthread': 4` (у автора не задан). Внесено до первого прогона. user/real после пробного прогона —
  8,10/9,02 с, вложенных пулов нет.
- Совместимость, по ошибкам прогонов:
  - `pd.set_option('future.infer_string', False)` после импорта pandas. pandas 3 читает строки в тип `str`
    (`smoke1.log`: `dtypes: float64(8), int64(130), str(5)`), проверка автора `dtype == 'object'` в ячейке 27
    не находит ни одной колонки, кодировщик не создаётся, и ячейка падает:
    `smoke1.log`: `NameError: name 'le' is not defined. Did you mean: 'len'?` (строка `del le`). С опцией строки —
    `object`, как их читал pandas 2018 года; кодируются idhogar, dependency, edjefe, edjefa.
  - `verbose_eval=True` снят с `lgb.train` (ячейка 31): `smoke2.log`:
    `TypeError: train() got an unexpected keyword argument 'verbose_eval'` (удалён в LightGBM 4). Без
    `valid_sets` он ничего не печатал, на модель не влияет.
- Параметры, которые xgboost 3.4.1 не использует (`n_estimators`, `scale_pos_weight`, `silent`, `verbose`), оставлены
  как у автора: xgboost только предупреждает. Перебора множеств, `inplace=True` на колонке нет.
- Seed. Запуск автора: xgboost `seed` 44 как у автора, LightGBM на seed библиотеки по умолчанию (05.11 m; seed
  не добавлен). Шумовой запуск (`patches-noise.json`): xgboost `seed` 44 → 1, в `params` LightGBM добавлен
  `'seed': 1`.
