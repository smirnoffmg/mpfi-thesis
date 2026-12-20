# Правки скрипта infinitewing/lightgbm-example для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, LightGBM 4.7.0).
`patches.json` — запуск с seed автора, `patches-noise.json` — шумовой запуск; файлы совпадают во всём, кроме seed.

- Ввод: `../input/train.tsv` и `../input/test.tsv` (TSV, `QUOTE_NONE`) заменены на обучающую и отложенную части
  общего разбиения в CSV, как их пишет `tools/parts.py`; в отложенной части `train_id` переименован в `test_id`,
  как в тестовом файле соревнования. Строки частей после чтения совпадают со строками таблицы адаптера
  (проверено по всем колонкам).
- Вывод: посылка пишется в `/work/out/sub.csv`; сняты импорт matplotlib и графики важности признаков
  (`lgb.plot_importance`, `plt.savefig`, с. 158–160) — только вывод.
- Совместимость, без изменения логики:
  - `fillna(na_value, inplace=True)` на колонке цены заменён присваиванием: в pandas 3 при copy-on-write `inplace`
    на колонке таблицу не меняет, и следующий `astype(np.int16)` падает на NaN (`IntCastingNaNError`, проверено
    на 2 000 строк). Такой же `fillna(-1, inplace=True)` у колонок `_cat` не тронут: там NaN не бывает (коды взяты
    по объединению значений train и test, NaN совпадает с NaN при `merge`), pandas только предупреждает
    (`ChainedAssignmentError`).
  - `lgb.Dataset(..., max_bin=8192)` → `params={'max_bin': 8192}` (`TypeError` в LightGBM 4.7.0: аргумента
    больше нет); `categorical_feature` перенесён из `lgb.train` в `lgb.Dataset`, `early_stopping_rounds` и
    `verbose_eval` → callbacks `lgb.early_stopping(20)`, `lgb.log_evaluation(10)` (LightGBM 4 убрал эти
    аргументы `lgb.train`).
  - В `params` добавлен `'num_threads': 4` — столько же потоков, сколько у адаптера при `CES_N_JOBS=4`
    (автор число потоков не задаёт; это ресурс, а не логика).
- Шумовой запуск (`patches-noise.json`): в `params` добавлены `'seed': 2` и `'data_random_seed': 2`; у автора
  seed LightGBM не задан (значения по умолчанию, `data_random_seed` 1). Разбиения для ранней остановки
  (`random_state = i`, 0–3) автор задал сам, они не меняются.
- Порядок кодов категорий у автора — порядок итерации `set` строк, он зависит от hash seed интерпретатора;
  `PYTHONHASHSEED` в запусках не задавался, каждый запуск шёл в своём процессе.
