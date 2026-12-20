# Правки скрипта anokas/simple-xgboost-btb-0-27 для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, numpy 2.5.3, xgboost 3.4.1).
`patches.json` — прогон автора (seed xgboost по умолчанию, 0), `patches-noise.json` — шумовой прогон; оба файла полные,
пути записаны заполнителем `/work/`.

- Ввод: `../input/train.csv`, `test.csv` → `/work/train_part.csv`, `/work/test_part.csv` (обучающая и отложенная части
  общего разбиения, 20.10/2; `tools/parts.py`).
- Вывод: `xgb1.csv` → `/work/out/xgb1.csv` с `float_format='%.17g'`, чтобы вероятности float32 не теряли разряды в тексте.
- Ограничение потоков: `params['nthread'] = 4` (машину делят другие прогоны). Вложенных пулов нет: user/real полного
  прогона 5,55/4,46 = 1,2.
- Совместимость, каждая — после ошибки прогона на срезе 10000 строк:
  - `from sklearn.cross_validation import train_test_split` → `sklearn.model_selection` (лог 1:
    `ModuleNotFoundError: No module named 'sklearn.cross_validation'`);
  - `feval=gini_xgb` → `custom_metric=gini_xgb` (лог 2: `TypeError: train() got an unexpected keyword argument 'feval'`);
    по документации xgboost 3.4.1 `custom_metric` получает при встроенной цели преобразованные предсказания
    (вероятности), как их получал `feval`; ранняя остановка идёт по последней метрике последнего набора — `valid-gini`,
    встроенный logloss печатается рядом, как и прежде;
  - `dtype=np.float` → `dtype=float` в `gini` (лог 3: `AttributeError: module 'numpy' has no attribute 'float'`).
- Не правилось (только предупреждения): позиционный `watchlist` (`FutureWarning: Pass evals as keyword args`) и
  `params['silent']` (`Parameters: { "silent" } are not used`).
- Пропущенных ячеек нет: печать форм, колонок и `sub.head()` оставлена.
- Шумовой прогон (`patches-noise.json`): к тем же правкам добавлено `params['seed'] = 1` — seed xgboost по умолчанию (0)
  заменён. Разбиение на обучение и валидацию остаётся с `random_state=4242` автора.
