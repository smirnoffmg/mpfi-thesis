# Правки скрипта opanichev/lgb-as-always для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, LightGBM 4.7.0,
imbalanced-learn 0.14.2, category-encoders 2.11.2), из папки прогона `seed_a/` или `seed_b/`.

- Ввод: `../input/train.csv`, `test.csv` → `../train_part.csv`, `../test_part.csv` — обучающая и отложенная части
  по домохозяйствам (20.10/9).
- Вывод: посылка меток остаётся в папке прогона; файл вероятностей (строка 321) пишется в `probas/`, чтобы
  в папке прогона была одна посылка для `tools/compare.py`.
- Совместимость, без изменения логики:
  - `pd.set_option('future.infer_string', False)` — строки как `object`, как их читал pandas 2018 года (иначе в
    `dependency` нельзя записать число, а `LabelEncoder` строк 63–70 не находит колонок `object`).
  - Строки 35 и 47: в pandas 2018 года `df_all[c].values` колонки `object` — вид на данные таблицы, цикл
    строк 37–43 пишет числа прямо в `df_all['dependency']`, и `df_all[c].apply(lambda x: 1 if x == s else 0)`
    сравнивает со строками "no"/"yes" уже числа: колонки `dependency_no` и `dependency_yes` нулевые. В pandas 3
    `.values` только для чтения; правка — `.values.copy()` и сравнение по этому массиву
    (`pd.Series(x).apply(...)`), что даёт те же нулевые колонки. Поведение старого pandas проверено на
    pandas 1.5.3 (до Copy-on-Write) на игрушечной таблице: обе колонки нулевые.
  - `RandomUnderSampler.fit_sample` → `fit_resample` (imbalanced-learn переименовал метод).
  - `early_stopping_rounds=100, verbose_eval=100` → `callbacks=[lgb.early_stopping(100), lgb.log_evaluation(100)]`
    (LightGBM 4 убрал аргументы).
- Не тронуто: `num_threads` 6 у автора (адаптер — `CES_N_JOBS`, по умолчанию 1; результат совпал побитово),
  `HashingEncoder` с пулом процессов по умолчанию (адаптер хеширует в одном процессе, хеш строки от процесса не
  зависит).
- Шумовой запуск (`patches-noise.json` = эти правки плюс): `RepeatedKFold(random_state=0)` → 1,
  `RandomUnderSampler(random_state=0)` → 1, в `lgb_params` добавлены `bagging_seed` 4 и `feature_fraction_seed` 3
  (у автора — значения LightGBM по умолчанию 3 и 2); это то, что адаптер делает с seed 1.
