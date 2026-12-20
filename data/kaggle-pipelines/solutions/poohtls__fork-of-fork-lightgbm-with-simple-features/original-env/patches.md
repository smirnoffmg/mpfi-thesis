# Правки скрипта poohtls/fork-of-fork-lightgbm-with-simple-features для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, LightGBM 4.7.0).
`patches.json` — запуск с seed автора, `patches-noise.json` — шумовой запуск (то же плюс смена seed).

- Ввод: `../input/application_train.csv`, `application_test.csv` → обучающая и отложенная части общего разбиения
  (`tools/parts.py`) без колонок побочных агрегатов кадра; побочные таблицы (`bureau`, `bureau_balance`,
  `previous_application`, `POS_CASH_balance`, `installments_payments`, `credit_card_balance`) — строки клиентов кадра
  (как в адаптере, `bureau_balance` — по их кредитам бюро): агрегаты по клиенту от этого не меняются.
- Вывод: посылка в `/private/tmp/pooh-lgb/work/seed_a/` (шумовой запуск — `seed_b/`); вызов `display_importances`
  (только график `lgbm_importances01.png`) снят вместе с импортом matplotlib и seaborn — их нет в окружении.
- Совместимость, без изменения логики: `pd.set_option('future.infer_string', False)` — строки как `object`, как их
  читал pandas 2018 года (иначе `one_hot_encoder` по `dtype == 'object'` их не видит); `pd.get_dummies(...,
  dtype=np.uint8)` — dummy-колонки uint8, как в pandas 0.23; `df.append(test_df)` → `pd.concat([...], sort=True)`
  (append удалён; pandas 0.23 при разных колонках — в test нет TARGET — сортировал их); `replace(365243, np.nan,
  inplace=True)` на колонке → присваивание (в pandas 3 inplace на колонке не доходит до таблицы);
  `df[live].sum(axis=1)` → `sum(axis=1, numeric_only=True)` (в `live` попадают `FLAG_OWN_CAR`/`FLAG_OWN_REALTY`
  со значениями Y/N; pandas 0.23 при неудаче суммы по всем колонкам отбрасывал нечисловые);
  `verbose=100, early_stopping_rounds=200` в `fit` → callbacks `early_stopping(200)`, `log_evaluation(100)`
  (LightGBM 4); аргумент `silent=-1` снят (в LightGBM 4 его нет, он только глушил сообщения); в LightGBM подаются
  матрицы float без имён (`.to_numpy(dtype=float)` у `train_x`, `valid_x` и `test_df[feats]`): LightGBM 4 не
  принимает JSON-символы в именах признаков («Spouse, partner»). `train_x` в `eval_set` остаётся тем же объектом,
  что и в `fit`, поэтому LightGBM, как и прежде, считает его обучающим набором и не останавливается по нему.
- Шумовой запуск (решение 01.11 (a): автор не задаёт seed LightGBM): `random_state=47` у `KFold` → 48 и
  `random_state=1` у `LGBMClassifier` — это адаптер с model seed 1. Запуск автора оставляет KFold 47 и сиды
  LightGBM по умолчанию — адаптер с model seed 0.
- `nthread=4` автора оставлен; адаптер в сверке запущен с `CES_N_JOBS=4`.
