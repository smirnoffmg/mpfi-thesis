# Правки ноутбука cast42/lightgbm-model-explained-by-shap для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, LightGBM 4.7.0).
`patches.json` — запуск с семенами автора (в `params` семени нет, работают семена LightGBM по умолчанию);
`patches-noise.json` — тот же файл плюс `'seed' : 1` в `params` (шумовой запуск).

- Ввод: все `../input/*.csv` → `/work/*.csv`. Входные файлы строит `build_inputs.py WORKDIR` из вывода
  `tools/parts.py`: `application_train.csv` и `application_test.csv` — колонки заявки обучающей и отложенной
  частей (первые 122/121 колонки кадра адаптера, имена `_x` возвращены), `sample_submission.csv` — `SK_ID_CURR`
  отложенной части в порядке `test_part.csv`; побочные таблицы (`bureau`, `bureau_balance`,
  `previous_application`, `POS_CASH_balance`, `credit_card_balance`, `installments_payments`) — строки клиентов
  обеих частей (`bureau_balance` — строки их записей бюро), как их читает адаптер: средние по клиенту от этого не
  меняются.
- Вывод: посылка в `/work/out/subm_lgbm_auc<score>.csv`.
- Пропущены ячейки, которые только рисуют или показывают и ничего не дают посылке: 11–54 (shap: значения и
  графики, `value_counts`, `describe`, гистограмма) и 58 (печать min/max). Ячейка 9 (AUC на всей обучающей таблице)
  оставлена: из неё имя файла посылки.
- Совместимость, без изменения логики, каждая — после ошибки в прогоне:
  - сняты импорты matplotlib и seaborn (`ModuleNotFoundError`; нужны только графикам);
  - `pd.set_option('future.infer_string', False)` после импорта pandas — строки как `object`, как их читал pandas
    автора; в pandas 3 они `str`, и `dtype == 'object'` (ячейка 4: one-hot `previous_application`, factorize
    заявки) молча пропускал бы текстовые колонки — ошибка `dtype 'str' does not support operation 'mean'` на
    `prev.groupby(...).mean()` это показала;
  - `groupby('SK_ID_CURR').mean()` → `mean(numeric_only=True)` для `buro_full`, `prev`, `pos`, `cc_bal`
    (старый pandas сам отбрасывал строковые колонки, pandas 2+ падает);
  - `early_stopping_rounds= 30, verbose_eval= 10` → `callbacks=[lgb.early_stopping(30), lgb.log_evaluation(10)]`
    (LightGBM 4);
  - в `lgb.Dataset` подаётся матрица без имён (`to_numpy(dtype=float)`): LightGBM 4 не принимает JSON-символы в
    именах признаков («Cash X-Sell: low»). `lgbm.predict` на DataFrame работает без правки.
- Потоки: `'num_threads' : 4` уже стоит в `params` автора, правка не нужна.
- Семя: автор семени не задаёт; LightGBM засеян по умолчанию (feature_fraction_seed 2 и др.), поэтому это не случай
  01.11 (a). Шумовой запуск — `'seed' : 1`. `subsample` без `bagging_freq` мешков не тянет; случайна только
  выборка колонок (`colsample_bytree` 0.9234). Разбиение на валидацию (`random_state=1301`) автор зафиксировал,
  оно не меняется.
