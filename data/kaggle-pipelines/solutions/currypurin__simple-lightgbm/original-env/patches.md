# Правки ноутбука currypurin/simple-lightgbm для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, LightGBM 4.7.0).

- Ввод: `application_train.csv`, `application_test.csv` (ячейка 1) → обучающая и отложенная части общего разбиения
  (`tools/parts.py`) в `/private/tmp/ces-currypurin__simple-lightgbm/work/`; `sample_submission.csv` (ячейка 13) →
  колонка `SK_ID_CURR` отложенной части (у нашей отложенной части нет своей пробной посылки).
- Вывод: `simple_light_gbm.csv` — в каталог `$OUT`; снята печать `os.listdir("../input")` (ячейка 0).
- Пропущены ячейки 2–6 и 8 (просмотр данных, `display`), 12 и 14 (печать предсказаний); оставлены 0, 1, 7, 9–11,
  13, 15.
- Совместимость, без изменения логики: `early_stopping_rounds=50`, `verbose=5` в `fit` → callbacks LightGBM 4
  `lgb.early_stopping(50)`, `lgb.log_evaluation(5)`.
- Сид (решение 01.11a): автор не задаёт seed LightGBM; в `LGBMClassifier` добавлен `random_state` из переменной
  `LGB_SEED`: 0 — запуск автора, 1 — шумовой запуск. Разбиение для ранней остановки — авторское `random_state=42`
  в обоих запусках. С настройками LightGBM по умолчанию бустинг ничего не выбирает случайно, и оба запуска
  совпадают.
- Потоки LightGBM — по умолчанию автора (все ядра); адаптер — `CES_N_JOBS=2`.
