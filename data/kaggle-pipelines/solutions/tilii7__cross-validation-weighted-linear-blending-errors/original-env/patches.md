# Правки ноутбука tilii7/cross-validation-weighted-linear-blending-errors для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, scipy 1.18.1,
LightGBM 4.7.0). `patches.json` — запуск с seed автора, `patches-noise.json` — шумовой запуск; оба полные,
пути через `/work/`.

- Ввод: `../input/train.tsv` и `../input/test.tsv` (`sep='\t'`) → `/work/train_part.csv` и `/work/test_part.csv`
  (обучающая и отложенная части общего разбиения 20.10/2, `tools/parts.py`). В отложенной части ключ строки —
  `train_id`, поэтому `df_test['test_id']` и `drop(['test_id'])` читают `train_id`. Строковые колонки,
  прочитанные из CSV, совпадают с кадром адаптера (пропуски и значения сверены).
- Вывод: посылка смеси (последняя посылка ячейки 9, 21.10/1) пишется в `/work/out/submission_blend.csv` с
  `float_format='%.17g'` вместо `'%.6f'`. Остальные файлы ячейки 9 (out-of-fold и три посылки отдельных моделей)
  пишутся, как у автора, в текущую папку.
- Пропущена ячейка 7 (только графики, `plt.savefig`/`plt.show`; в посылку ничего не передаёт) и импорт
  `matplotlib.pyplot`, нужный только ей. Строка `%matplotlib inline` снимается `tools/to_script.py`.
- Затравка (01.11 a): начальные веса 20 запусков `minimize` (ячейка 5) автор берёт из несеянного глобального
  `np.random.uniform`; перед циклом добавлено `np.random.seed(1001)` (в шумовом запуске 1002). Адаптер берёт их из
  `np.random.RandomState(<seed модели>)` — тот же поток чисел.
- Совместимость, без изменения логики, каждая — после ошибки в прогоне оригинала на срезе 10 000 строк:
  - `pd.get_dummies(..., sparse=True).values` → `sparse=False` с `.astype(float)`: pandas 3 падает
    `ValueError: fill_value must be a valid value for the SparseDtype.subtype` (смешение категории и целой
    колонки `shipping`); числа те же (0/1 и `shipping`).
  - `KFold(n_splits=folds, random_state=1001)` → `KFold(n_splits=folds)`: scikit-learn 1.9 падает
    `ValueError: Setting a random_state has no effect since shuffle is False`; без перемешивания seed и у автора
    ничего не менял, фолды позиционные.
  - `lgb.Dataset(..., max_bin=4095)` → `params={'max_bin': 4095}`: LightGBM 4 падает
    `TypeError: Dataset.__init__() got an unexpected keyword argument 'max_bin'`.
  - `early_stopping_rounds=100, verbose_eval=50` → `callbacks=[lgb.early_stopping(100), lgb.log_evaluation(50)]`:
    LightGBM 4 падает `TypeError: train() got an unexpected keyword argument 'early_stopping_rounds'`.
- Потоки: LightGBM у автора уже ограничен `'nthread': 4`; SGD, Ridge (sag) и векторизаторы однопоточные.
  user/real: 1,0 на срезе 10 000 строк, 1,3 на полных прогонах оригинала (27,6 с / 20,8 с), вложенных пулов нет.
- Шумовой запуск (`patches-noise.json`): все seed автора 1001 → 1002 — `random_state` у `SGDRegressor` и `Ridge`,
  `'seed'` у LightGBM, `np.random.seed` перед поиском весов; больше ничего.
