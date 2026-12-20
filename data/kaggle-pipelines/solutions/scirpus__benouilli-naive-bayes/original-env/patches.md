# Правки скрипта scirpus/benouilli-naive-bayes для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, xgboost 3.4.1).
Два файла правок: `patches.json` — запуск с seed автора, `patches-noise.json` — шумовой запуск; во втором
отличается только `params["seed"] = 1`.

- Ввод: `../input/train.csv`, `test.csv` → `/work/train_part.csv`, `/work/test_part.csv` (обучающая и отложенная
  части общего разбиения 20.10/2).
- Вывод: посылка `2ndnbxgbtest.csv` → `/work/out/` (её читает `compare.py`); прогнозы по обучающим строкам
  `2ndnbxgbtrain.csv` → `/work/`, чтобы в каталоге посылки был один файл. Вычисления не тронуты.
- Потоки: в параметры xgboost добавлен `params["nthread"] = 4` (у автора не задан, по умолчанию все ядра; на машине
  работают другие агенты). Внесено до первого пробного прогона; user/real пробного прогона 5,81/3,14 — вложенные
  пулы не протекают, threadpoolctl не нужен.
- Совместимость (20.10/7): после `import pandas as pd` — `pd.set_option('future.infer_string', False)`. Ошибка
  первого пробного прогона (10 000 строк обучающей части): `ValueError: could not convert string to float: 'C'`
  (строка 38 лога, из `MungeData`, строка 46 скрипта — `train[features].astype(float)`): pandas 3 читает текст в тип
  `str`, проверка автора `dtype == 'object'` (строка 32) его не видит, текстовые колонки не кодируются. С опцией
  текст читается как `object`, как в pandas времени автора; `astype(str)` в `Binarize` снова делает пропуск
  категорией `'nan'`. Адаптер делает то же явно (`_as_str`).
- Шум: xgboost без seed у автора (по умолчанию 0); seed автора — 0, шумовой запуск — `params["seed"] = 1`.
  Других случайных шагов нет (BernoulliNB детерминирован).
- `silent=True` в `xgb.DMatrix` и `params["silent"]` оставлены: xgboost 3.4.1 не падает на них, только
  предупреждает, что `silent` не используется.
