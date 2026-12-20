# Правки скрипта ievgenvp/lgbm-custom-randomizedsearchcv-lb-283 для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, numpy 2.5.3, scikit-learn 1.9.1,
LightGBM 4.7.0). `patches.json` — запуск с seed автора, `patches-noise.json` — шумовой запуск; оба файла полные,
пути — заглушка `/work/`.

- Ввод и вывод: `../input/train.csv`, `test.csv` → обучающая и отложенная части общего разбиения (20.10/2);
  посылка `lgbm_5m.csv` → `/work/seed_a/` (шумовой запуск — `/work/seed_b/`).
- Потоки: в словарь параметров поиска (строки 140–152, он же уходит в пять итоговых моделей) добавлено
  `'num_threads': 4` — ограничение до первого прогона, рядом работают другие агенты. Пробный прогон на 10000 строк:
  user 3,13 с при real 2,47 с, вложенных пулов нет.
- Seed, 01.11 (a): поиск тянет параметры через `random.choice` модуля `random`, который автор не засевает
  (`np.random.seed(17)` в строке 25 на него не действует, numpy в скрипте ничего не тянет). Добавлено
  `random.seed(17)` (запуск автора; адаптер на seed 17 тянет те же наборы) и `random.seed(18)` в шумовом запуске.
  LightGBM в запуске автора остаётся на своих seed по умолчанию (05.11 m); в шумовом запуске в параметры добавлен
  `'seed': 1`. Фолды StratifiedKFold без перемешивания, случайности нет.
- Совместимость, каждая — после ошибки прогона на срезе (`smoke/`, 10000 строк обучающей части, стратифицированно):
  - `import matplotlib.pyplot as plt` снят: `ModuleNotFoundError: No module named 'matplotlib'` (log1, строка 17
    скрипта); `plt` в скрипте не используется.
  - `np.NaN` → `np.nan` (строки 34, 38): `AttributeError: np.NaN was removed in the NumPy 2.0 release` (log2).
  - `df[zero_list] = df[zero_list].fillna(0)` (строки 56, 60) → по `list(dict.fromkeys(zero_list))`:
    `ValueError: Columns must be same length as key` (log3) — `zero_list` дважды называет `ps_car_12`, pandas 3
    не принимает повтор слева от присваивания. Заполнение то же, каждая колонка один раз.
  - `early_stopping_rounds=5, verbose_eval=5` → `callbacks=[lgb.early_stopping(5), lgb.log_evaluation(5)]`:
    `TypeError: train() got an unexpected keyword argument 'early_stopping_rounds'` (log4).
  - `dtype=np.float` → `dtype=float` в `gini` (строка 105): `AttributeError: module 'numpy' has no attribute
    'float'` (log5).
  - `lgb.Dataset(X, Y)` → `lgb.Dataset(X, Y, free_raw_data=False)` (строка 227):
    `LightGBMError: Cannot change max_bin after constructed Dataset handle.` на второй итоговой модели (log6).
    LightGBM 4 сам пересобирает Dataset под новые параметры, если сырые данные не освобождены; так каждая из пяти
    моделей бинуется со своим `max_bin`. В LightGBM 2.0.10 (исходник `basic.py`, `_update_params`, прочитан на
    GitHub; версия ядра автора не записана — не проверено запуском) построенный Dataset не пересобирался, и все пять
    моделей обучались на бинах первого набора. Там же (`callback.py`, `engine.py` v2.0.10) ранняя остановка
    работала и под `dart`; LightGBM 4 отключает её с предупреждением. Оставлено поведение LightGBM 4, вопрос — в
    `check.json` (REVIEW).
- Без ошибки, но проверено: `inplace=True` в скрипте только на целых таблицах (`replace`, `drop`, `sort_values`),
  не на выбранной колонке — Copy-on-Write pandas 3 их не глушит.
- Ничего не пропущено: печать оценок фолдов (ROC AUC, Gini) и топ-5 остаётся в запуске.
