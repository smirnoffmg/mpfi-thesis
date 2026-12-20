# Правки скрипта jayakumar/variance-xgb-78346 для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, xgboost 3.4.1, psutil 7.2.2).
`patches.json` — запуск с seed автора, `patches-noise.json` — шумовой запуск; оба полные, пути через `/work/`.

- Ввод: пути по умолчанию `../input/train.csv` и `../input/test.csv` в `get_train_X_df`, `get_train_y_values`,
  `get_test_X_df`, `get_test_id_df` → `/work/train_part.csv` и `/work/test_part.csv` (`parts.py`). Обучающая часть —
  80000 строк, меньше предела автора в 100000 строк (`train_row_count_limit`), так что читается вся.
- Вывод: посылка `submission_xgb_a….csv` (имя с оценками на development-части) пишется в `/work/out/`.
- Совместимость, без изменения логики: `pd.set_option('future.infer_string', False)` — текст как `object`, как его
  читал pandas 2015 года (иначе `select_dtypes(include=['object'])` не видит текстовые колонки);
  `sklearn.cross_validation` → `sklearn.model_selection`; `date_parser=lambda …` → `date_format=` с тем же форматом
  (pandas 3 убрал `date_parser`); `psutil.Process(...).get_memory_info()` → `memory_info()` (psutil 3+); у
  `DTypeSelector` добавлен `__sklearn_is_fitted__`, возвращающий True (scikit-learn 1.3+ отказывается вызывать
  `transform` у Pipeline, последний шаг которого не хранит состояния); `eval_metric='logloss'` перенесён из `fit` в
  конструктор XGBClassifier (xgboost 2+).
- Без seed у автора (решение 01.11 (a)): `train_test_split` development-части получил `random_state=0`. Эта часть
  идёт только в `eval_set` (ранняя остановка закомментирована) и в печать оценок; модель обучается на всех строках.
- Шумовой запуск: `seed=1337` → `seed=1338`, `random_state=0` → `random_state=1`. У бустера нет выборки строк и
  колонок, поэтому seed предсказаний не меняет: оба запуска совпадают точно.
- Запуск: `OMP_NUM_THREADS=4` (общие ядра машины; число потоков то же, что у адаптера при `CES_N_JOBS=4`).
