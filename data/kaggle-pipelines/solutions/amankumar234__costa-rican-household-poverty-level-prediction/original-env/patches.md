# Правки ноутбука amankumar234/costa-rican-household-poverty-level-prediction для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, LightGBM 4.7.0).

- Ввод: `train.csv`, `test.csv` → `/work/train_part.csv`, `/work/test_part.csv` — обучающая и отложенная части
  по домохозяйствам (20.10/9). `sample_submission.csv` (Id теста Kaggle, длина не совпадает с отложенной частью) →
  колонка `Id` из `/work/test_part.csv` с заглушкой `Target=4`; ячейка 57 перезаписывает `Target` предсказаниями.
- Вывод: закомментированная автором запись посылки (ячейка 59) → `samp_sub.to_csv('/work/out/sub1.csv', index=False)`.
  Предсказание теста (ячейка 54) и подстановка его в посылку (ячейка 57) у автора есть; добавлена только запись файла.
- Пропущены ячейки 44–46: байесовский подбор настроек LightGBM только печатает лучший результат, модель ячейки 47
  задана вручную (num_leaves 200 вне перебора 30–80).
- Совместимость, без изменения логики: сняты импорты matplotlib (графиков нет), xgboost, catboost и bayes_opt
  (модели не используются; bayes_opt нужен только пропущенным ячейкам 44–46); `fillna(method='bfill'|'ffill',
  inplace=True)` → `bfill(inplace=True)` / `ffill(inplace=True)` (в pandas 3 параметра `method` нет:
  `TypeError: NDFrame.fillna() got an unexpected keyword argument 'method'`).
- Запуски шли с `OMP_NUM_THREADS=4` (общая машина; адаптер задаёт LightGBM `n_jobs=4` через `CES_N_JOBS=4`).
- Шумовой запуск (`patches-noise.json`): `random_state=42` → 43 у LGBMClassifier (ячейка 47) и у `train_test_split`
  (ячейка 49); остальное как в `patches.json`.
