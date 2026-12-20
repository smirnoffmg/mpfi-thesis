# Правки скрипта tilii7/olivier-lightgbm-parameters-by-bayesian-opt для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, LightGBM 4.7.0).

- Ввод: `../input/*.csv` → рабочая папка сверки. `application_train.csv` и `application_test.csv` — колонки
  исходной таблицы заявок из обучающей и отложенной частей общего разбиения (`tools/parts.py`, без цели у
  отложенной); побочные таблицы — строки клиентов таблицы (`bureau_balance` — строки их кредитов бюро),
  скопированные как текст, как в адаптере: средние по клиенту и по кредиту от этого не меняются.
- Вывод: посылка в `$OUT/submission.csv`, файл OOF в `$OUT/oof.txt` (не `.csv`, чтобы в папке запуска была
  одна посылка). Сняты графики в конце `__main__` (важность признаков, ROC и PR-кривые) и импорт
  matplotlib/seaborn: они только рисуют.
- Совместимость, без изменения логики: `pd.set_option('future.infer_string', False)` — строки как `object`,
  как их читал pandas 2018 года (иначе проверки `dtype == 'object'` не находят текстовых колонок и
  factorize не выполняется); `groupby('SK_ID_CURR').mean()` → `mean(numeric_only=True)` для bureau,
  previous_application, POS_CASH и credit_card_balance (старый pandas сам отбрасывал строковые колонки);
  `verbose=100, early_stopping_rounds=100` в `fit` → callbacks `lgb.early_stopping(100)`,
  `lgb.log_evaluation(100)` (LightGBM 4); в LightGBM подаётся матрица без имён (`to_numpy(dtype=float)`):
  LightGBM 4 не принимает JSON-символы в именах признаков («Spouse, partner»). Матрица обучающего фолда
  остаётся тем же объектом в `eval_set`, поэтому LightGBM, как и у автора, узнаёт в ней обучающую выборку.
  `silent=-1` оставлен: LightGBM 4 только предупреждает о неизвестном параметре.
- Шумовой запуск: `StratifiedKFold(..., random_state=1001)` → `1002` (единственный seed автора; seed LightGBM
  у автора не задан и остаётся по умолчанию, как в адаптере).
