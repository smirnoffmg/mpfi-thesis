# Правки скрипта albinocordeiro/variance-xgb-78020-7-74gb-14-6mins для E71 (20.10/7)

Оригинал (скрипт Python 3, 2015) запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1,
xgboost 3.4.1) из рабочей папки, где лежат `train_part.csv`, `test_part.csv` (`tools/parts.py`).

- Ввод: `../input/train.csv` → `train_part.csv`, `../input/test.csv` → `test_part.csv` (умолчания четырёх функций
  чтения, строки 358–371; обучающая и отложенная части общего разбиения, 20.10/2). Автор сам берёт из обучающего
  файла первые 10000 строк (`train_row_count_limit`, строка 480) — не тронуто.
- Вывод: посылка в каталог из переменной `E71_OUT` (`seed_a`, `seed_b`); для этого добавлен `import os`.
- Ничего не пропущено: это скрипт, а не ноутбук.
- Совместимость: `sklearn.cross_validation` → `sklearn.model_selection` (модуль удалён в scikit-learn 0.20);
  `date_parser=lambda t: pd.to_datetime(t, format=...)` → `date_format=...` с тем же форматом (`date_parser`
  удалён в pandas 3); `eval_metric='logloss'` и `early_stopping_rounds=1` перенесены из `fit` в конструктор
  `XGBClassifier` (xgboost 2+). Параметр `silent` xgboost 3 не знает и только предупреждает — оставлен.
  Строки pandas 3 читает как `str`; `select_dtypes(include=['object'])` их по-прежнему берёт (с предупреждением
  об устаревании), поэтому `future.infer_string` не тронут.
- Сид (решение 01.11, а): `train_test_split` отделения development-части в скрипте без seed; добавлен
  `random_state` из переменной `E71_SEED`. Тем же значением задан `random_state` у `XGBClassifier` — у автора seed
  бустера не задан, то есть 0. Запуск «автора» — `E71_SEED=0` (совпадает с умолчанием бустера), шумовой —
  `E71_SEED=1`.
