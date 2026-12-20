# Правки скрипта tunguz/xgb-simple-features для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, xgboost 3.4.1).

- Ввод: `../input/application_train.csv`, `application_test.csv` → обучающая и отложенная части общего разбиения
  без колонок побочных агрегатов кадра; побочные таблицы (`bureau`, `bureau_balance`, `previous_application`,
  `POS_CASH_balance`, `installments_payments`, `credit_card_balance`) — строки клиентов кадра (как в адаптере,
  `bureau_balance` — по их кредитам бюро): агрегаты по клиенту от этого не меняются.
- Вывод: посылка в `/private/tmp/tunguz-xgb/work/seed_a/` (шумовой запуск — `seed_b/`); `.npy` оофа и посылки
  пишутся в рабочий каталог запуска, как у автора.
- Совместимость, без изменения логики: снят импорт matplotlib и seaborn (только `display_importances`, который
  не вызывается); `pd.set_option('future.infer_string', False)` — строки как `object`, как их читал pandas 2018 года
  (иначе `one_hot_encoder` по `dtype == 'object'` их не видит); `pd.get_dummies(..., dtype=np.uint8)` — dummy-колонки
  uint8, как в pandas 0.23 (bool pandas 3 после `max` и левого соединения с пропусками становится `object`, и
  xgboost отказывается от таблицы; адаптер подаёт признаки матрицей float, значения те же); `df.append(test_df)` → `pd.concat([...], sort=True)`
  (append удалён; pandas 0.23 при разных колонках — в test нет TARGET — сортировал их); `replace(365243, np.nan,
  inplace=True)` на колонке → присваивание (в pandas 3 inplace на колонке не доходит до таблицы);
  `df[live].sum(axis=1)` → `sum(axis=1, numeric_only=True)` (в `live` попадают `FLAG_OWN_CAR`/`FLAG_OWN_REALTY`
  со значениями Y/N; pandas 0.23 при неудаче суммы по всем колонкам отбрасывал нечисловые);
  `eval_metric` и `early_stopping_rounds` переданы модели, а не `fit` (xgboost 2+); ±inf в признаках
  (`PAYMENT_PERC`, `APP_CREDIT_PERC`, отношения к нулю) → ±максимум float32: xgboost 1.x+ отказывается от inf,
  xgboost 2018 года принимал его как значение больше всех.
- Шумовой запуск: `random_state=1054` разбиения на фолды → 1055, `seed=27` модели → 28 (адаптер с model seed 1).
