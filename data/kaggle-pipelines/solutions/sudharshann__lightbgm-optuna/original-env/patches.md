# Правки ноутбука sudharshann/lightbgm-optuna для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, LightGBM 4.7.0).

- Ввод: `../input/higgs-boson/training.zip`, `test.zip` → обучающая и отложенная части общего разбиения (20.10/2).
  В части нет `Weight` (колонка только обучающей таблицы, 12.10/12), поэтому в ячейке 6 удаляются `EventId` и `Label`.
  Метка `Label` в части уже 1/0 (`s`/`b`); `LabelEncoder` ячейки 3 оставляет её такой же (b < s, 0 < 1).
- Вывод: в ячейку 13 дописана посылка `/work/out/submission.csv` — `EventId` и `Prediction`, вероятность класса `s`
  (`model.predict_proba`) в порядке `test_part.csv`; автор посылает метки `predict` при 0,5.
- Пропущены: чтение `random_submission.zip` (1), печать колонок (5), исследование Optuna (7–9: печатает лучшие
  значения, параметры модели автор вписал руками в ячейку 10, дальше результат исследования не читается),
  метки, обратное кодирование, ранги и запись посылки автора (14–19).
- Совместимость: сняты импорты matplotlib и seaborn (ячейки 0 и 4; графиков нет) и `optuna` (нужен только
  пропущенным ячейкам 7–9); `early_stopping_rounds=300, verbose=1` в `fit` → `callbacks=[lightgbm.early_stopping(300),
  lightgbm.log_evaluation(1)]` (LightGBM 4 убрал эти аргументы), для этого добавлен `import lightgbm`.
- Seed: у автора `LGBMClassifier` без seed; для сверки передан `random_state=0` (адаптер при seed 0 ставит тот же).
  Шумовой запуск: `random_state=1`. Seed разбиения ранней остановки (`random_state=0`, ячейка 11) не тронут.
- Пути `/work/` при запуске на Mac заменялись на рабочую папку во временном каталоге; оба запуска с
  `OMP_NUM_THREADS=2`, адаптер с `CES_N_JOBS=2`.
