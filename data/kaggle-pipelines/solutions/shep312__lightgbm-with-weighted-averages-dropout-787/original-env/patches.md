# Правки скрипта shep312/lightgbm-with-weighted-averages-dropout-787 для E71 (20.10/7, 01.11a)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, LightGBM 4.7.0).
`patches.json` — запуск автора, `patches-noise.json` — шумовой запуск; различаются только seed.

- Ввод: `input_dir` → `$E71_WORK`; `application_train.csv`, `application_test.csv` → `train_part.csv`,
  `test_part.csv` общего разбиения (20.10/2), из них берутся колонки заявки до `AMT_REQ_CREDIT_BUREAU_YEAR`
  (в таблице `tools/parts.py` за ними идут агрегаты адаптера). Побочные таблицы — строки клиентов таблицы
  (`bureau_balance` — их записей бюро), как в адаптере (`adapter.side_tables`).
- Вывод: посылка в `$E71_OUT/submission.csv`; не пишутся `processed_input_data.csv` (строка 181, промежуточный файл)
  и график важности (строки 255–261, снят и импорт matplotlib).
- Совместимость, без изменения логики:
  - `pd.set_option('future.infer_string', False)` — строки как `object`, как их читал pandas 2018 года
    (иначе `dtypes == 'object'` не находит текстовых колонок);
  - `prev_app_df[c].replace(365243, np.nan, inplace=True)` → присваивание: при copy-on-write pandas 3 цепочечная
    замена на месте ничего не меняет, старый pandas менял таблицу;
  - `agg_and_merge`: `mean` с `numeric_only=True` (старый pandas молча отбрасывал строковые колонки); для `max`/`min`
    отбрасывается текстовая колонка, где у какого-то клиента есть и пропуск, и строка — так делал pandas 0.23:
    его запасной путь `np.max` на такой группе падал с TypeError, и колонка пропускалась
    (`groupby.py`, `_cython_agg_blocks` и `groupby_function`, `nanops._get_values` подставляет ±inf вместо NaN).
    На этих данных так выпадают `NAME_TYPE_SUITE` и `PRODUCT_COMBINATION` предыдущих заявок; новый pandas их оставил бы;
  - взвешенное среднее кредитных карт берётся по нестроковым колонкам: pandas 0.23 пропускал колонку, на которой
    `np.average` падал с TypeError, новый поднимает ошибку;
  - `groupby(...)['a', 'b', ...]` → `[['a', 'b', ...]]` (кортеж ключей удалён в pandas 2);
  - `early_stopping_rounds`, `verbose_eval` → callbacks LightGBM 4; LightGBM 4 отключает раннюю остановку для dart
    («Early stopping is not available in dart mode»), CV идёт все 600 раундов, как и в адаптере;
  - ключ `cv_results['auc-mean']` → `'valid auc-mean'` (LightGBM 4);
  - `value_counts` в pandas 2 называет колонку `count` — оставлено как есть, значения те же.
- Seed (01.11a): автор не задаёт seed LightGBM (её значения по умолчанию), `lgb.cv` перемешивает фолды с seed 0
  по умолчанию. Запуск автора: в `lgbm_params` добавлен `'seed': 0` (фолды — seed 0 по умолчанию), шумовой:
  `'seed': 1` и `lgbm.cv(seed=1)`. Адаптер передаёт свой model_seed в оба места; сверка — при seed 0.
- Потоки: `'num_threads': 4` в `lgbm_params`, адаптер запускается с `CES_N_JOBS=4`.
