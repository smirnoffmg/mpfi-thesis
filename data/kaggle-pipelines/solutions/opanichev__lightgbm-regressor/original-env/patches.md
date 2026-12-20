# Правки скрипта opanichev/lightgbm-regressor для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, LightGBM 4.7.0,
haversine 2.9.0), из папки прогона (`seed_a/`, `seed_b/`) с `OMP_NUM_THREADS=1`, как адаптер (`num_threads` 1).

- Ввод: `../input/train.csv`, `test.csv` → `../train_part.csv`, `../test_part.csv` (общее разбиение 20.10/2);
  чтение `sample_submission.csv` снято (переменная `ss` нигде не используется). Вывод не менялся:
  `submission_lgbm.csv` пишется в папку прогона.
- Ввод: из списка удаляемых колонок строки 48 убран `dropoff_datetime` — в таблице соревнования
  (`kaggle_frame`, TRAIN_ONLY) её нет; автор её и так выбрасывает до модели.
- Совместимость: `verbose_eval=1` → `callbacks=[lgb.log_evaluation(1)]` (LightGBM 4 убрал параметр).
- Совместимость: из `params` убран `'early_stopping_round': 20`. Метрики `rmsle` в LightGBM нет (неизвестное имя
  пропускается, `metric.cpp`/`c_api.cpp` v2.0.4), поэтому на 10 % валидации ничего не считается. Последний запуск
  ядра — 2017-07-21 (Kaggle API), актуальный LightGBM тогда — v2.0.4 (тег 2017-06-30): его `engine.py` не читает
  `early_stopping_round` из `params` (это пришло с PR #806, 2017-08-18), а C++ останавливает рано только в цикле CLI.
  У автора каждый бустер обучался все 100 раундов. LightGBM 4 превращает параметр в callback, который падает
  с `ValueError: For early stopping, at least one dataset and eval metric is required for evaluation`
  (проверено на адаптере). Та же правка в адаптере.
- Шумовой запуск (`patches-noise.json`): `train_test_split(..., random_state=i)` → `random_state=i + 5`, то есть
  разбиения 5–9, как у адаптера с seed 1. Свои seed LightGBM автор не задавал (бэггинга и выборки признаков нет),
  они остаются по умолчанию в обоих запусках; `random.seed(0)` и `np.random.seed(0)` ни на что не влияют.
