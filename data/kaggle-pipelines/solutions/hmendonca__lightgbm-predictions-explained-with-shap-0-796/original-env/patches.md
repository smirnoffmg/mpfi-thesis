# Правки ноутбука hmendonca/lightgbm-predictions-explained-with-shap-0-796 для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, LightGBM 4.7.0);
`patches.json` — запуск автора, `patches-noise.json` — шумовой.

- Ввод: `../input/application_train.csv`, `application_test.csv` → обучающая и отложенная части общего разбиения
  (`tools/parts.py`), из них оставлены колонки исходной таблицы заявок (адаптер держит в кадре и агрегаты побочных
  таблиц, ноутбук строит их сам). Побочные таблицы `bureau`, `previous_application`, `POS_CASH_balance`,
  `installments_payments`, `credit_card_balance` — строки клиентов обеих частей, `bureau_balance` — строки их
  кредитов бюро, без изменения значений (как в адаптере, `adapter.side_tables`): агрегаты по клиенту от этого не
  меняются. `sample_submission.csv` → `SK_ID_CURR` отложенной части в её порядке. Каталог ввода —
  `/private/tmp/hmendonca/work/`.
- Вывод: файлы oof и посылки — в `work/out/`; сверяется посылка второго прогона (ячейка 13). Сохранение
  `merged_df.csv.gz` (ячейка 4) снято, график значений SHAP (`display_shapley_values`) не вызывается.
- Пропущены ячейки 7–11 (объяснения SHAP и графики, в модель не входят); оставлены 1–5 и 13.
- Совместимость, без изменения логики:
  - сняты импорты `shap`, matplotlib, seaborn (только графики и SHAP, см. ниже); добавлен `import lightgbm as lgb`;
  - `pd.set_option('future.infer_string', False)` — строки как `object`, как их читал pandas 2018 года (иначе
    `dtype == 'object'` не находит текстовых колонок);
  - `df.append(test_df)` → `pd.concat([df, test_df], sort=True)`: `append` удалён; pandas 0.23 (Python 3.6.6 в
    метаданных ноутбука, Kaggle 2018) при несовпадающих колонках (в test нет TARGET) сортировал их;
  - `col.replace(365243, np.nan, inplace=True)` → присваивание (6 мест): в pandas 3 (copy-on-write) замена на месте
    в колонке до таблицы не доходит; в pandas 0.23 доходила;
  - `df[live].sum(axis=1)` → `numeric_only=True`: в `live` попадают `FLAG_OWN_CAR`, `FLAG_OWN_REALTY` (Y/N), pandas
    0.23 при ошибке отбрасывал нечисловые колонки, pandas 3 падает;
  - `.mad(axis=1, skipna=True)` удалён в pandas 2 → формула pandas 1 (среднее модулей отклонений от среднего строки);
  - LGBMClassifier: снят `silent=-1` (нет в LightGBM 4); `verbose=1000, early_stopping_rounds=300` в `fit` →
    callbacks `log_evaluation(1000)`, `early_stopping(300)`; в LightGBM подаётся матрица без имён
    (`to_numpy(dtype=float)`; LightGBM 4 не принимает JSON-символы в именах признаков: «Spouse, partner»), имена
    признаков для отбора по-прежнему из `test_df.columns`;
  - `shap.TreeExplainer(clf).shap_values(valid_x)` → `clf.booster_.predict(valid_x, pred_contrib=True)`: shap 2018 года
    для LightGBM возвращал pred_contrib самого LightGBM (ячейка 9 автора: «this old version of shap uses the last
    index to store the base value» — раскладка pred_contrib), современный shap считает по своей реализации и тянет
    numba.
- Seed (решение 01.11a): у LGBMClassifier автор не задаёт `random_state` (сиды C++ по умолчанию; при
  colsample_bytree 0,95 выбор колонок от них зависит); добавлен `random_state=SEED`, тот же seed, что у KFold
  (`random_state=47` → `SEED`). Запуск автора — `SEED = 47`, шумовой — `SEED = 1` (и KFold, и LightGBM).
