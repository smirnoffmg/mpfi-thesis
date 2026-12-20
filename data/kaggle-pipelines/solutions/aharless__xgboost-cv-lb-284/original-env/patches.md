# Правки ноутбука aharless/xgboost-cv-lb-284 для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, xgboost 3.4.1,
numba 0.68.1). Два файла правок, каждый полный: `patches.json` — запуск автора (seed_a), `patches-noise.json` —
шумовой запуск (seed_b). Пути записаны через `/work/`; ячейки не пропускаются.

- Ввод (ячейка 6): `../input/train.csv`, `../input/test.csv` → `/work/train_part.csv`, `/work/test_part.csv`
  (обучающая и отложенная части общего разбиения, 20.10/2); `na_values="-1"` автора сохранено.
- Вывод: посылка (ячейка 14) → `/work/seed_a/xgb_submit.csv` (`/work/seed_b/...` в шумовом),
  `float_format='%.17g'` вместо `'%.6f'`, чтобы сверять счёты без округления; файл валидации (ячейка 13) →
  `/work/xgb_valid_seed_a.csv` (`_seed_b`), формат автора.
- Ограничение потоков (допустимая правка): `n_jobs=4` в `XGBClassifier` ячейки 11 — ноутбук делит 12 ядер
  с другими прогонами. Вложенных пулов нет: user/real полного прогона 10,01/6,25 с.
- Совместимость, после ошибок прогона:
  - `@jit` → `@jit(forceobj=True)` у `eval_gini` (ячейка 4). Ошибка дымового прогона, строка
    `print( "  Gini = ", eval_gini(y_valid, pred) )`: `numba.core.errors.TypingError: Failed in nopython mode
    pipeline ... Cannot determine Numba type of <class 'pandas.Series'>`. В numba 0.59+ `@jit` по умолчанию
    nopython; старые версии откатывались в object mode (по документации numba, не запускалось).
    Функция только печатает Gini валидации, в посылку не попадает.
  - `y_valid_pred = 0*y` → `(0*y).astype(float)` (ячейка 9). Ошибка: `TypeError: Invalid value '[0.08336169
    0.10096914 ...]' for dtype 'int64'` в `y_valid_pred.iloc[test_index] = pred`. pandas 3 не повышает тип
    при записи; старый pandas молча делал колонку float64 (не запускалось). Только валидационные предсказания.
- Seeds: `KFold(random_state=1)` и `np.random.seed(0)` автора не меняются. Глобальный генератор numpy нужен
  только `add_noise` при `noise_level=0` (умножение на 1), в посылку его выборки не попадают (05.11 p).
  XGBoost у автора без seed — библиотечное значение 0 (05.11 m), запуск автора его не трогает.
- Шумовой запуск: в `XGBClassifier` добавлено `random_state=1`.
