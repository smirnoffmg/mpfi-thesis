# Правки скрипта viv696/baseline для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, xgboost 3.4.1).

- Ввод: `../input/train.csv`, `test.csv` → обучающая и отложенная части (`../train_part.csv`, `../test_part.csv`,
  запуск из папки `seed_a`/`seed_b`). Вывод — `submission_baseLine.csv` в папке запуска, как у автора.
- Совместимость: условие `train[c].dtype == 'object'` (l. 13) дополнено строковым типом pandas 3
  (`or pd.api.types.is_string_dtype(train[c])`): pandas 3 читает текстовые колонки как `str`, а не `object`, и без
  правки LabelEncoder не применяется, а TruncatedSVD падает на строках. Логика та же, что у pandas 2017 года.
  Параметры `n_trees` и `silent` xgboost 3.4.1 не знает и пропускает с предупреждением, `reg:linear` принимает
  как устаревшее имя — правок не понадобилось.
- Шум (`patches-noise.json`): те же правки, `random_state=420` → 421 у всех пяти разложений и `'seed': 1` в
  `xgb_params` (по умолчанию у xgboost seed 0). Это соответствует seed 1 адаптера (разложения 420 + s, XGBoost s).
