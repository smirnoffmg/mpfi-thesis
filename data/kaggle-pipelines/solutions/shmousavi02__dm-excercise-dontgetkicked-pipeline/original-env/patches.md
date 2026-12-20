# Правки ноутбука shmousavi02/dm-excercise-dontgetkicked-pipeline для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, numpy 2.5.3,
scorecardbundle 1.2.2). `patches.json` — запуск с seed автора, `patches-noise.json` — шумовой запуск.

- Ввод: `/kaggle/input/DontGetKicked/training.csv` → обучающая часть общего разбиения (`/work/train_part.csv`);
  отложенная часть (`/work/test_part.csv`, RefId как индекс) проходит `initial_preproc` с временной колонкой
  IsBadBuy = 0, которая сразу удаляется (ячейка 3), и приписывается к X_test автора сразу после его разбиения 70/30
  (ячейка 5). Все шаги, которые ноутбук делает с X_test (отбор колонок, диапазоны, импутеры, ChiMerge, степенное
  преобразование), построчные и обучены на X_train, поэтому строки X_test автора от этого не меняются, а отложенные
  строки идут тем же путём. В конце ячейки 32 отложенные строки отделяются обратно (`X_hold_transformed`), X_test
  трёх наборов возвращается к строкам автора — печатаемые F1 прежние.
- Вывод: после ячейки 38 вероятности `pipe_1` (последний фит PipeLine 1, на преобразованном наборе) по отложенным
  строкам пишутся в `/work/out/proba.csv` в порядке `test_part.csv`.
- Пропущены: ячейка 25 (`pip install scorecardbundle` — не Python; пакет стоит в окружении), 33 и 49 (CSV-выгрузки
  наборов), 40–41, 43–44, 46–47 (PipeLine 2–4, не выбранные автором).
- Совместимость: `pd.set_option('future.infer_string', False)` — строки как object, как в pandas автора (иначе
  `select_dtypes(include=['object'])` не видит категориальные колонки); `drop(columns=..., axis=1)` →
  `drop(columns=...)` (pandas 3 не принимает оба аргумента).
- Шумовой запуск: IsolationForest `random_state` 42 → 43, дерево PipeLine 1 `random_state` 111 → 112; разбиение
  70/30 (`random_state=717`) — протокол автора, в обоих запусках прежнее.
- При запуске на Mac `/work/` подставляется путём рабочей папки.
