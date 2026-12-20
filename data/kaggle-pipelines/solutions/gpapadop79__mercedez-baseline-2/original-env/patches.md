# Правки скрипта gpapadop79/mercedez-baseline-2 для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, xgboost 3.4.1).

- Ввод: `../input/train.csv`, `test.csv` → обучающая и отложенная части общего разбиения (`tools/parts.py`,
  каталог сверки `/private/tmp/gp79/work`); вывод — `seed_a/submission_baseLine.csv` (у шумового запуска `seed_b/`).
- Совместимость: проверка `train[c].dtype == 'object'` дополнена строковым типом pandas 3
  (`pd.api.types.is_string_dtype`) — pandas автора читал X0–X8 как `object`; без правки LabelEncoder не
  применяется и PCA падает на строках.
- Seed (решение 01.11 a): `xgb.train` у автора без seed — в `xgb_params` добавлен `'seed': 42`, как у его PCA и
  FastICA; адаптер получает тот же seed моделью.
- Шумовой запуск: все `random_state=42` (TruncatedSVD, PCA, FastICA) → 43 и `'seed': 43`.
- `'n_trees'` и `'silent'` xgboost 3.4.1 не знает и пишет предупреждение; у автора они тоже ничего не задавали
  (число деревьев — `num_boost_round`), оставлены.
